"""Generate function signatures from functions and JSON schemas.

This module provides utilities to represent tool definitions as human-readable
function signatures, which LLMs can understand more easily than raw
JSON schemas. Used by code mode to present tools as callable functions.
"""

from __future__ import annotations

__all__ = (
    'FunctionSignature',
    'FunctionParam',
    'TypeSignature',
    'TypeFieldSignature',
    'TypeExpr',
    'SimpleTypeName',
    'SimpleTypeExpr',
    'LiteralTypeExpr',
    'GenericTypeExpr',
    'UnionTypeExpr',
)

import keyword
import re
from collections import Counter
from collections.abc import Iterable, Iterator, Mapping
from contextvars import ContextVar
from dataclasses import dataclass, field
from types import MappingProxyType
from typing import Any, Literal, TypeAlias, assert_never, cast

# Set during rendering and consulted by `TypeSignature.display_name`. A type uses the name `get_conflicting_type_names`
# gave it when rendering with the set that call returned. The mapping (e.g. {'User': 'tool_a_User'}) covers the types
# such a set has no name for, and all of them when rendering with any other set.
_type_name_overrides: ContextVar[tuple[_RenamedTypes, dict[str, str]]] = ContextVar(
    '_type_name_overrides', default=({}, {})
)

# =============================================================================
# Type expression tree
# =============================================================================


SimpleTypeName = Literal['str', 'int', 'float', 'bool', 'Any', 'None']


@dataclass
class SimpleTypeExpr:
    """A simple named type like `str`, `int`, `Any`, `None`."""

    name: SimpleTypeName
    kind: Literal['simple'] = 'simple'

    def __str__(self) -> str:
        return self.name


@dataclass
class LiteralTypeExpr:
    """A Literal type expression like `Literal['a', 'b']` or `Literal[42]`."""

    values: list[Any]
    kind: Literal['literal'] = 'literal'

    def __str__(self) -> str:
        return f'Literal[{", ".join(repr(v) for v in self.values)}]'


@dataclass
class GenericTypeExpr:
    """A generic type expression like `list[User]`, `dict[str, User]`, `tuple[int, str]`."""

    base: str
    args: list[TypeExpr]
    kind: Literal['generic'] = 'generic'

    def __str__(self) -> str:
        return f'{self.base}[{", ".join(str(a) for a in self.args)}]'


@dataclass
class UnionTypeExpr:
    """A union type expression like `User | None`, `str | int`."""

    members: list[TypeExpr]
    kind: Literal['union'] = 'union'

    def __str__(self) -> str:
        return ' | '.join(str(m) for m in self.members)


TypeExpr: TypeAlias = 'TypeSignature | SimpleTypeExpr | LiteralTypeExpr | GenericTypeExpr | UnionTypeExpr'
"""A type expression node in the signature's type tree."""


# =============================================================================
# Signature dataclasses
# =============================================================================


# One level of nesting inside a rendered docstring (Google style: four spaces).
_DOC_INDENT = '    '

# Keeps arbitrary description text from breaking the generated `"""..."""` literal:
# backslashes would start escape sequences, null bytes are rejected by compile(),
# and quotes could terminate the delimiter.
_DESCRIPTION_ESCAPES = str.maketrans({'\\': '\\\\', '\0': '\\x00', '"': '\\"'})


_NON_IDENTIFIER_CHAR_RE = re.compile(r'[^a-zA-Z0-9_]')


def _is_python_identifier(name: str) -> bool:
    """Whether `name` can be written as a Python parameter or class attribute name."""
    return name.isidentifier() and not keyword.iskeyword(name)


def _to_python_identifier(name: str) -> str:
    """Turn a JSON schema property name into a valid Python identifier.

    Replaces characters outside `[a-zA-Z0-9_]` with `_`, prepends `_` if the result starts
    with a digit, and appends `_` if it is a Python keyword (`from` becomes `from_`).
    """
    sanitized = _NON_IDENTIFIER_CHAR_RE.sub('_', name)
    if sanitized and sanitized[0].isdigit():
        sanitized = f'_{sanitized}'
    if keyword.iskeyword(sanitized):
        sanitized = f'{sanitized}_'
    return sanitized or '_'


def _render_comment(text: str, indent: str = '') -> list[str]:
    """Render a description as a list of indented `#` comment lines."""
    # compile() rejects null bytes anywhere in the source, comments included.
    return [f'{indent}# {line}'.rstrip() for line in text.strip().replace('\0', '\\x00').splitlines()]


def _render_description(text: str, indent: str = '') -> list[str]:
    """Render a description as a list of indented docstring lines."""
    text = text.strip().translate(_DESCRIPTION_ESCAPES)
    description_lines = text.splitlines()
    if len(description_lines) > 1:
        lines = [f'{indent}"""']
        for line in description_lines:
            lines.append(f'{indent}{line}' if line.strip() else '')
        lines.append(f'{indent}"""')
        return lines
    return [f'{indent}"""{text}"""']


@dataclass(kw_only=True)
class TypeFieldSignature:
    """A single field in a TypedDict-style type definition."""

    name: str
    type: TypeExpr
    required: bool = False
    description: str | None = None
    kind: Literal['field'] = 'field'

    def __str__(self) -> str:
        """Render this field as a line in a TypedDict class body."""
        lines: list[str] = [f'    {self.name}: {_field_annotation(self)}']
        if self.description:
            lines.extend(_render_description(self.description, indent='    '))
        return '\n'.join(lines)


def _field_annotation(f: TypeFieldSignature) -> str:
    type_str = str(f.type)
    return type_str if f.required else f'NotRequired[{type_str}]'


def _render_functional_field(f: TypeFieldSignature) -> str:
    """Render a field as an entry of a functional `TypedDict(...)` definition's field dict.

    The key keeps the schema name, quoted. A description can't follow the entry as a docstring,
    so it goes in a comment above it.
    """
    lines = _render_comment(f.description, indent='    ') if f.description else []
    lines.append(f'    {f.name!r}: {_field_annotation(f)},')
    return '\n'.join(lines)


@dataclass(kw_only=True)
class TypeSignature:
    """A TypedDict-style class definition with named fields."""

    name: str

    description: str | None = None

    fields: dict[str, TypeFieldSignature] = field(default_factory=dict[str, TypeFieldSignature])
    kind: Literal['type'] = 'type'

    @property
    def display_name(self) -> str:
        """The type name, or the one rendering context calls for when some names have to change."""
        renamed, overrides = _type_name_overrides.get()
        entry = renamed.get(id(self))
        if entry is not None and entry[0] is self:
            return entry[1]
        return overrides.get(self.name, self.name)

    def __str__(self) -> str:
        """Return the type name (for use in type expressions like `def foo(x: User)`)."""
        return self.display_name

    def render_definition(
        self, *, owner_name: str | None = None, conflicting_type_names: frozenset[str] = frozenset()
    ) -> str:
        """Render the full TypedDict class definition.

        Args:
            owner_name: The owning tool name, used to build prefixed type names
                for conflicting types (e.g. `get_user_Address`).
            conflicting_type_names: The set returned by `get_conflicting_type_names`.
                Only effective when `owner_name` is also provided.
        """
        if owner_name and conflicting_type_names:
            overrides = {n: f'{owner_name}_{n}' for n in conflicting_type_names}
            token = _type_name_overrides.set((_renamed_types(conflicting_type_names), overrides))
            try:
                return self._render_definition()
            finally:
                _type_name_overrides.reset(token)
        return self._render_definition()

    def _render_definition(self) -> str:
        """Render the full TypedDict class definition (internal, assumes overrides are set)."""
        if not all(_is_python_identifier(name) for name in self.fields):
            return self._render_functional_definition()
        lines = [f'class {self.display_name}(TypedDict):']
        if self.description:
            lines.extend(_render_description(self.description, indent='    '))
        if not self.fields:
            if not self.description:
                lines.append('    pass')
        else:
            for f in self.fields.values():
                lines.append(str(f))
        return '\n'.join(lines)

    def _render_functional_definition(self) -> str:
        """Render the definition with the functional `TypedDict` syntax.

        Used when a field name is a Python keyword (`from`) or not an identifier (`@type`), which the class
        syntax can't declare. The sandbox sees such an object as a `dict`, so the keys keep their schema names.
        """
        lines = _render_comment(self.description) if self.description else []
        lines.append(f'{self.display_name} = TypedDict({self.display_name!r}, {{')
        lines.extend(_render_functional_field(f) for f in self.fields.values())
        lines.append('})')
        return '\n'.join(lines)

    def structurally_equal(self, other: TypeSignature) -> bool:
        """Compare two TypeSignatures structurally, ignoring descriptions.

        Nested types compare by name only, so this can call two types equal that
        `FunctionSignature.get_conflicting_type_names` keeps apart.
        """
        if set(self.fields.keys()) != set(other.fields.keys()):
            return False
        for name, f in self.fields.items():
            other_f = other.fields[name]
            if f.required != other_f.required:
                return False
            if str(f.type) != str(other_f.type):
                return False
        return True


# New names by the `id` of the type they're for. The type is kept next to its name because a copy of the mapping still
# has the original types' ids, which can belong to other types by then.
_RenamedTypes: TypeAlias = Mapping[int, tuple[TypeSignature, str]]


class _ResolvedTypeNames(frozenset[str]):
    """The set `get_conflicting_type_names` returns, with the name it gave each type it renamed."""

    renamed: _RenamedTypes = MappingProxyType({})
    """Empty for a set built by calling this type, like `type(names)(names)`, which carries no new names."""


def _renamed_types(conflicting_type_names: frozenset[str]) -> _RenamedTypes:
    return conflicting_type_names.renamed if isinstance(conflicting_type_names, _ResolvedTypeNames) else {}


@dataclass(kw_only=True)
class FunctionParam:
    """A single parameter in a function signature."""

    name: str
    """The Python identifier the parameter renders as.

    This differs from its key in `FunctionSignature.params`, the JSON schema property name, when that name
    is a Python keyword or not an identifier: `from` renders as `from_` and `user-id` as `user_id`.
    """
    type: TypeExpr
    default: str | None = None
    description: str | None = None
    kind: Literal['param'] = 'param'

    def __str__(self) -> str:
        """Render this parameter as a function parameter string."""
        type_str = str(self.type)
        if self.default is not None:
            return f'{self.name}: {type_str} = {self.default}'
        return f'{self.name}: {type_str}'


@dataclass(kw_only=True)
class FunctionSignature:
    """Function signature shape with referenced type definitions.

    This class holds the structural data (params, return type, referenced types)
    needed to render a function signature. Name and description can be overridden
    at render time (e.g. from a `ToolDefinition`).
    """

    name: str
    description: str | None = None
    params: dict[str, FunctionParam] = field(default_factory=dict[str, FunctionParam])
    """Function parameters keyed by JSON schema property name, all rendered as keyword-only (JSON schema doesn't
    distinguish positional/keyword)."""

    return_type: TypeExpr
    """The return type expression."""

    referenced_types: list[TypeSignature] = field(default_factory=list[TypeSignature])
    """TypedDict class definitions needed by the signature."""

    is_async: bool = False
    """Whether the underlying function is async."""

    kind: Literal['function'] = 'function'

    def render(
        self,
        body: str,
        *,
        name: str | None = None,
        description: str | None = None,
        is_async: bool | None = None,
        conflicting_type_names: frozenset[str] = frozenset(),
    ) -> str:
        """Render the signature with a specific body.

        Sets `_type_name_overrides` so that dedup-prefixed types resolve
        correctly during rendering.

        Args:
            body: The function body (e.g. `'...'` or `'return await tool()'`).
            name: The function name (also used for dedup prefix resolution). Falls back to `self.name`.
            description: Optional docstring to include. Falls back to `self.description`.
            is_async: Override async rendering. If `None`, uses `self.is_async`.
            conflicting_type_names: The set returned by `get_conflicting_type_names`, whose names the types use.
                With any other set, a type whose name is in the set takes the function name as a prefix.
        """
        render_name = name or self.name
        description = description if description is not None else self.description
        overrides = {n: f'{render_name}_{n}' for n in conflicting_type_names}
        token = _type_name_overrides.set((_renamed_types(conflicting_type_names), overrides))
        try:
            return self._render(body, name=render_name, description=description, is_async=is_async)
        finally:
            _type_name_overrides.reset(token)

    def _render(
        self,
        body: str,
        *,
        name: str,
        description: str | None = None,
        is_async: bool | None = None,
    ) -> str:
        async_flag = is_async if is_async is not None else self.is_async
        prefix = 'async def' if async_flag else 'def'
        params_str = ', '.join(str(p) for p in self.params.values())

        return_str = str(self.return_type)
        if params_str:
            # Force keyword-only params so LLMs always use named arguments
            parts = [f'{prefix} {name}(*, {params_str}) -> {return_str}:']
        else:
            parts = [f'{prefix} {name}() -> {return_str}:']

        description_sections = [description] if description else []

        args_lines: list[str] = []
        for param in self.params.values():
            description_lines = (param.description or '').strip().splitlines()
            if not description_lines:
                continue
            first_line, *continuation = description_lines
            args_lines.append(f'{_DOC_INDENT}{param.name}: {first_line}')
            # Continuation lines nest one level past the parameter name
            args_lines.extend(f'{_DOC_INDENT * 2}{line}' for line in continuation)
        if args_lines:
            description_sections.append('\n'.join(['Args:', *args_lines]))
        description = '\n\n'.join(description_sections)

        if description:
            parts.extend(_render_description(description, indent='    '))

        parts.append(f'    {body}')

        return '\n'.join(parts)

    @classmethod
    def from_schema(
        cls,
        *,
        name: str,
        parameters_schema: dict[str, Any],
        return_schema: dict[str, Any] | None = None,
    ) -> FunctionSignature:
        """Build a FunctionSignature from JSON schemas.

        `name` is stored on the resulting signature and also used for generating
        fallback type names (e.g. `GetUserAddress`) when the schema has no `title`.

        Parameter and return schemas are processed independently — each resolves
        `$ref`s against its own `$defs`. Name collisions between parameter and return
        types (e.g. both define a `User` `$def` with different structures) are handled
        by `get_conflicting_type_names` at a later stage.
        """
        try:
            converted = _convert_schemas(name, parameters_schema, return_schema, _SchemaConversion())
        except RecursionError:
            # Typing the members of type lists recurses into their subschemas, which a deeply nested schema can't afford.
            converted = _convert_schemas(
                name, parameters_schema, return_schema, _SchemaConversion(plain_type_lists=True)
            )
        params, resolved_return_type, param_referenced, return_referenced = converted

        # Merge referenced types, deduplicating structurally identical types within this signature.
        # Cross-signature collisions are handled later by get_conflicting_type_names.
        all_referenced = list(param_referenced.values())
        classes = _structure_classes(_with_nested_types([*all_referenced, *return_referenced.values()]))
        for ret_type in return_referenced.values():
            existing = param_referenced.get(ret_type.name)
            if existing is not None and classes[id(existing)] == classes[id(ret_type)]:
                continue  # already present from param schema
            all_referenced.append(ret_type)

        return cls(
            name=name,
            params=params,
            return_type=resolved_return_type,
            referenced_types=all_referenced,
        )

    @staticmethod
    def get_conflicting_type_names(signatures: list[FunctionSignature]) -> frozenset[str]:
        """Identify TypedDict name conflicts across multiple tool signatures, and name the types involved.

        Each signature keeps all its referenced types (so it remains self-contained),
        but identical types (same name and structure all the way down) are unified to
        the same object instance.

        A type keeps its name unless a different type has it too. Then it takes the name of the
        first tool using it as a prefix (e.g. `get_user_Address`), and a number if that is taken.

        Returns the set of type names that had to change. It carries the new names, which apply
        when this set itself is passed on to `FunctionSignature.render(conflicting_type_names=...)`.
        A set derived from it, like `names | other` or `frozenset(names)`, carries no new names:
        rendering with one prefixes each type in it with the name of the function rendered.

        Render before resolving any of these signatures again, among other signatures: that can
        replace their types with identical ones this set has no names for.

        Use `collect_unique_referenced_types()` when rendering to emit each
        definition once.
        """
        FunctionSignature._unify_identical_types(signatures)
        types = FunctionSignature.collect_unique_referenced_types(signatures)
        owners = FunctionSignature._type_owners(signatures)
        counts = Counter(t.name for t in types)
        conflicting = {name for name, count in counts.items() if count > 1}

        # Names that stay are taken before any is generated, so a generated name can't take a real one.
        used = counts.keys() - conflicting
        renamed: dict[int, tuple[TypeSignature, str]] = {}
        for type_sig in types:
            if type_sig.name in conflicting:
                base = resolved = f'{owners[id(type_sig)]}_{type_sig.name}'
                suffix = 2
                while resolved in used:
                    resolved, suffix = f'{base}_{suffix}', suffix + 1
                used.add(resolved)
                renamed[id(type_sig)] = (type_sig, resolved)

        resolved_names = _ResolvedTypeNames(conflicting)
        resolved_names.renamed = renamed
        return resolved_names

    @staticmethod
    def _unify_identical_types(signatures: list[FunctionSignature]) -> None:
        """Make types with one name and one structure a single object everywhere, keeping the first seen."""
        # Some types are named by an expression but not listed: an unresolved `$ref`, or a return type `from_schema` merged.
        exprs = [expr for sig in signatures for expr in (*(p.type for p in sig.params.values()), sig.return_type)]
        listed = (t for sig in signatures for t in sig.referenced_types)
        types = _with_nested_types([*listed, *(t for expr in exprs for t in _types_in(expr))])

        classes = _structure_classes(types)
        first_of_class: dict[object, TypeSignature] = {}
        canonical = {id(t): first_of_class.setdefault(classes[id(t)], t) for t in types}

        for sig in signatures:
            sig.referenced_types = [canonical[id(t)] for t in sig.referenced_types]
            for param in sig.params.values():
                param.type = FunctionSignature._replace_types(param.type, canonical)
            sig.return_type = FunctionSignature._replace_types(sig.return_type, canonical)
        for type_sig in types:
            for f in type_sig.fields.values():
                f.type = FunctionSignature._replace_types(f.type, canonical)

    @staticmethod
    def _type_owners(signatures: list[FunctionSignature]) -> dict[int, str]:
        """The name of the first signature listing each type, by type identity."""
        owners: dict[int, str] = {}
        for sig in signatures:
            for type_sig in sig.referenced_types:
                owners.setdefault(id(type_sig), sig.name)
        return owners

    @staticmethod
    def _replace_types(expr: TypeExpr, canonical: dict[int, TypeSignature]) -> TypeExpr:
        """Point an expression at canonical types."""
        if isinstance(expr, TypeSignature):
            return canonical[id(expr)]
        if isinstance(expr, GenericTypeExpr):
            expr.args = [FunctionSignature._replace_types(arg, canonical) for arg in expr.args]
        elif isinstance(expr, UnionTypeExpr):
            expr.members = [FunctionSignature._replace_types(member, canonical) for member in expr.members]
        return expr

    @staticmethod
    def collect_unique_referenced_types(signatures: list[FunctionSignature]) -> list[TypeSignature]:
        """Collect unique TypeSignature objects from signatures, deduplicating by identity."""
        seen_ids: set[int] = set()
        result: list[TypeSignature] = []
        for sig in signatures:
            for type_sig in sig.referenced_types:
                if id(type_sig) not in seen_ids:
                    seen_ids.add(id(type_sig))
                    result.append(type_sig)
        return result

    @staticmethod
    def render_type_definitions(
        signatures: list[FunctionSignature],
        conflicting_type_names: frozenset[str],
    ) -> list[str]:
        """Render unique TypedDict definitions for a set of function signatures.

        A type whose name had to change uses the one `get_conflicting_type_names` gave it:
        a tool-name prefix (e.g. `get_user_Address`), and a number if that is taken too.

        Args:
            signatures: The function signatures passed to `get_conflicting_type_names`.
            conflicting_type_names: The set returned by `get_conflicting_type_names`.

        Returns:
            A list of rendered TypedDict class definitions as strings.
        """
        unique_types = FunctionSignature.collect_unique_referenced_types(signatures)
        if not unique_types:
            return []

        owner_for = FunctionSignature._type_owners(signatures)

        return [
            tsig.render_definition(owner_name=owner_for[id(tsig)], conflicting_type_names=conflicting_type_names)
            for tsig in unique_types
        ]


# Shared singletons
_ANY = SimpleTypeExpr('Any')
_NONE = SimpleTypeExpr('None')


# =============================================================================
# JSON schema to signature conversion
# =============================================================================


_JSON_SIMPLE_TYPE_TO_PYTHON: dict[str, SimpleTypeName] = {
    'string': 'str',
    'integer': 'int',
    'number': 'float',
    'boolean': 'bool',
    'null': 'None',
}

_JSON_TYPE_TO_PYTHON: dict[str, str] = {
    **_JSON_SIMPLE_TYPE_TO_PYTHON,
    'array': 'list',
    'object': 'dict',
}


# Names of the non-object defs currently being resolved inline. A non-object def has no
# TypedDict to point at, so a self-referential one (`type Json = str | list[Json]`) would
# recurse forever; `_build_and_register_type` solves the same problem for object defs by
# registering a placeholder before it walks the fields.
_resolving_refs: ContextVar[frozenset[str]] = ContextVar('_resolving_refs', default=frozenset())

# Set while converting an `array` member of a type list, or an `object` member without `properties`. Types are
# registered by `title` or path and the first one wins, so such a member registers no type, which keeps it from taking
# a name from an object elsewhere in the schema. An object inside it renders unnamed, except a `$ref` to a def that has
# its own name.
_unnamed_objects: ContextVar[bool] = ContextVar('_unnamed_objects', default=False)

# The most inline `$ref` resolutions one `from_schema` call takes. A chain of defs that each refer to the next twice
# takes 2**(n + 1) - 1 of them for n levels, and the work and the rendered text grow with their number, so a `$ref`
# past the budget resolves to `Any` where it is. Each resolution counts as one whatever the def renders to, so the
# bound holds the work only for defs of a constant size.
_MAX_INLINE_RESOLUTIONS = 8_192


@dataclass
class _SchemaConversion:
    """The state of one `from_schema` call: the inline `$ref` resolutions it has taken and the text it rendered."""

    count: int = 0
    rendered: dict[int, tuple[TypeExpr, str]] = field(default_factory=dict[int, tuple[TypeExpr, str]])
    """The text of each union and generic type expression rendered so far and not yet used by its parent, by `id`."""
    def_types: set[int] = field(default_factory=set[int])
    """The `id` of each type registered under the name of the def it was built from."""
    plain_type_lists: bool = False
    """Whether every type list goes by its type names, except an object with `properties`, which stands alone."""


_schema_conversion: ContextVar[_SchemaConversion] = ContextVar('_schema_conversion')


def _convert_schemas(
    name: str,
    parameters_schema: dict[str, Any],
    return_schema: dict[str, Any] | None,
    conversion: _SchemaConversion,
) -> tuple[dict[str, FunctionParam], TypeExpr, dict[str, TypeSignature], dict[str, TypeSignature]]:
    """The params, return type, and the types each of the two refers to."""
    token = _schema_conversion.set(conversion)
    try:
        # Process parameter schema with its own $defs
        param_defs = parameters_schema.get('$defs', {})
        param_referenced: dict[str, TypeSignature] = {}
        _process_schema_defs(param_defs, param_referenced, name)
        params = _build_params_from_schema(parameters_schema, param_defs, param_referenced, name)

        # Process return schema independently (its own $defs)
        return_type: TypeExpr = _ANY
        return_referenced: dict[str, TypeSignature] = {}
        if return_schema is not None:
            return_defs = return_schema.get('$defs', {})
            _process_schema_defs(return_defs, return_referenced, name)
            return_type = _schema_to_type_expr(return_schema, return_defs, return_referenced, name, path='Return')
        return params, return_type, param_referenced, return_referenced
    finally:
        _schema_conversion.reset(token)


def _json_type_to_python(json_type: str) -> SimpleTypeExpr:
    """Convert a JSON type string to a SimpleTypeExpr."""
    return SimpleTypeExpr(_JSON_SIMPLE_TYPE_TO_PYTHON.get(json_type, 'Any'))


_NON_ALNUM_RE = re.compile(r'[^a-zA-Z0-9]')


def _to_pascal_case(s: str) -> str:
    """Convert a string to PascalCase."""
    s = _NON_ALNUM_RE.sub('_', s)
    parts = s.split('_')
    result = ''.join(part.capitalize() for part in parts if part)
    if result and result[0].isdigit():
        result = '_' + result
    return result


def _path_to_typename(tool_name: str, path: str) -> str:
    """Convert a traversal path to a unique TypedDict name.

    Examples:
        _path_to_typename('get_user', '') -> 'GetUser'
        _path_to_typename('get_user', 'address') -> 'GetUserAddress'
        _path_to_typename('get_user', 'home.address') -> 'GetUserHomeAddress'
    """
    parts = [tool_name] + [p for p in path.split('.') if p]
    return ''.join(_to_pascal_case(p) for p in parts)


def _normalize_schema_node(node: dict[str, Any] | bool) -> dict[str, Any]:
    """Normalize a JSON Schema node to a dict.

    Per the JSON Schema spec, `True` and `False` are valid schemas anywhere a schema may
    appear (most commonly as `additionalProperties`, but also as a property value or an
    `allOf`/`anyOf`/`oneOf`/`items`/`$defs` member). `True` (equivalent to `{}`) permits any
    value; `False` permits none and is *not* equivalent to `{}`. Neither the "anything" nor
    the "nothing" case maps to a precise Python type here, so we deliberately collapse both to
    an empty schema, which the walker renders as `Any` — the practical fallback for the model.
    Non-bool nodes are returned unchanged.

    Called at every point where a nested node may be a raw schema, so no walker has to
    special-case the boolean form.
    """
    return {} if isinstance(node, bool) else node


def _process_schema_defs(
    defs: dict[str, dict[str, Any]],
    referenced_types: dict[str, TypeSignature],
    tool_name: str,
) -> None:
    """Process $defs from a JSON schema, adding TypeSignatures for object-type definitions."""
    for def_name, def_schema_raw in defs.items():
        def_schema = _normalize_schema_node(def_schema_raw)
        if def_schema.get('type') == 'object' and 'properties' in def_schema:
            if def_name not in referenced_types:
                _build_and_register_type(
                    def_name, def_schema, defs, referenced_types, tool_name, def_name, from_def=True
                )


def _build_params_from_schema(
    schema: dict[str, Any],
    defs: dict[str, dict[str, Any]],
    referenced_types: dict[str, TypeSignature],
    tool_name: str,
) -> dict[str, FunctionParam]:
    """Convert a JSON schema to a dict of FunctionParam objects."""
    properties = schema.get('properties', {})
    required = set(schema.get('required', []))
    param_names = _python_param_names(properties)

    required_params: dict[str, FunctionParam] = {}
    optional_params: dict[str, FunctionParam] = {}

    for prop_name, prop_schema_raw in properties.items():
        prop_schema = _normalize_schema_node(prop_schema_raw)
        type_expr = _schema_to_type_expr(prop_schema, defs, referenced_types, tool_name, prop_name)
        description = prop_schema.get('description', '') or None
        param_name = param_names[prop_name]

        if 'default' in prop_schema:
            default_str = repr(prop_schema['default'])
            optional_params[prop_name] = FunctionParam(
                name=param_name, type=type_expr, default=default_str, description=description
            )
        elif prop_name in required:
            required_params[prop_name] = FunctionParam(
                name=param_name, type=type_expr, default=None, description=description
            )
        else:
            # Optional without default — add | None
            if _schema_allows_null(prop_schema):
                optional_params[prop_name] = FunctionParam(
                    name=param_name, type=type_expr, default='None', description=description
                )
            else:
                nullable_expr = UnionTypeExpr(members=[type_expr, _NONE])
                optional_params[prop_name] = FunctionParam(
                    name=param_name, type=nullable_expr, default='None', description=description
                )

    return {**required_params, **optional_params}


def _python_param_names(property_names: Iterable[str]) -> dict[str, str]:
    """Map each schema property name to the Python identifier its parameter renders as.

    A name that is already a valid identifier keeps it. Any other name is sanitized by
    `_to_python_identifier`, then numbered (`user_id_2`, `user_id_3`, ...) if another parameter
    already has that name.
    """
    names = list(property_names)
    taken = {name for name in names if _is_python_identifier(name)}
    param_names: dict[str, str] = {}
    for name in names:
        if _is_python_identifier(name):
            param_names[name] = name
            continue
        param_name = base = _to_python_identifier(name)
        suffix = 2
        while param_name in taken:
            param_name, suffix = f'{base}_{suffix}', suffix + 1
        taken.add(param_name)
        param_names[name] = param_name
    return param_names


def _schema_allows_null(schema: dict[str, Any]) -> bool:
    """Check if a schema already allows null values."""
    schema_type = schema.get('type')
    if isinstance(schema_type, list) and 'null' in schema_type:
        return True
    if 'anyOf' in schema:
        return any(_normalize_schema_node(s).get('type') == 'null' for s in schema['anyOf'])
    if 'oneOf' in schema:
        return any(_normalize_schema_node(s).get('type') == 'null' for s in schema['oneOf'])
    return False


def _schema_to_type_expr(
    schema: dict[str, Any] | bool,
    defs: dict[str, dict[str, Any]],
    referenced_types: dict[str, TypeSignature],
    tool_name: str,
    path: str,
) -> TypeExpr:
    """Convert a JSON schema to a TypeExpr."""
    schema = _normalize_schema_node(schema)

    # Handle $ref
    if '$ref' in schema:
        return _ref_to_expr(schema['$ref'], defs, referenced_types, tool_name, path)

    # Handle anyOf/oneOf (union types)
    if 'anyOf' in schema:
        return _handle_union_schema(schema['anyOf'], defs, referenced_types, tool_name, path)
    if 'oneOf' in schema:
        return _handle_union_schema(schema['oneOf'], defs, referenced_types, tool_name, path)

    # Handle allOf
    if 'allOf' in schema:
        if len(schema['allOf']) == 1:
            return _schema_to_type_expr(schema['allOf'][0], defs, referenced_types, tool_name, path)
        return _ANY

    # Handle const
    if 'const' in schema:
        return LiteralTypeExpr([schema['const']])

    # Handle enum
    if 'enum' in schema:
        return LiteralTypeExpr(schema['enum'])

    # Handle by type
    schema_type = schema.get('type')
    return _type_to_expr(schema_type, schema, defs, referenced_types, tool_name, path)


def _ref_to_expr(
    ref: str,
    defs: dict[str, dict[str, Any]],
    referenced_types: dict[str, TypeSignature],
    tool_name: str,
    path: str,
) -> TypeExpr:
    """Convert a `$ref` to a TypeExpr."""
    ref_name = ref.split('/')[-1]
    if (expr := _unnamed_ref_to_expr(ref_name, defs, referenced_types)) is not None:
        return expr
    # Only an inline def gets this far while objects render unnamed, and it is resolved even when its name is taken.
    registered = {} if _unnamed_objects.get() else referenced_types
    # Ensure referenced def generates TypeSignature if needed
    if ref_name in defs and ref_name not in registered:
        ref_schema = _normalize_schema_node(defs[ref_name])
        if ref_schema.get('type') == 'object' and 'properties' in ref_schema:
            _build_and_register_type(ref_name, ref_schema, defs, referenced_types, tool_name, path, from_def=True)
        elif '$ref' not in ref_schema:
            # Only object defs become TypedDicts. Pydantic emits enums, constrained
            # aliases, list aliases and unions as non-object defs, which would render as
            # a bare class name that is never defined, so resolve them inline instead:
            # `Literal[...]`, `int`, `list[str]`, `int | None`.
            resolving = _resolving_refs.get()
            if ref_name in resolving:
                # A self-referential non-object def has no finite inline expression and no
                # TypedDict to name, so `Any` keeps the rendered signature self-contained.
                return _ANY
            resolutions = _schema_conversion.get()
            resolutions.count += 1
            if resolutions.count > _MAX_INLINE_RESOLUTIONS:
                return _ANY
            token = _resolving_refs.set(resolving | {ref_name})
            try:
                return _schema_to_type_expr(ref_schema, defs, referenced_types, tool_name, path)
            finally:
                _resolving_refs.reset(token)
    # Return the TypeSignature object if available, otherwise the name
    if ref_name in referenced_types:
        return referenced_types[ref_name]
    return TypeSignature(name=ref_name)


def _unnamed_ref_to_expr(
    ref_name: str, defs: dict[str, dict[str, Any]], referenced_types: dict[str, TypeSignature]
) -> TypeExpr | None:
    """What a `$ref` renders as where no type is registered, or `None` if it resolves as it does elsewhere."""
    if not _unnamed_objects.get():
        return None
    if ref_name not in defs:
        return _ANY
    ref_schema = _normalize_schema_node(defs[ref_name])
    if ref_schema.get('type') == 'object' and 'properties' in ref_schema:
        # The def's own type can be read. Another schema's type under the same name would describe the wrong fields.
        built = referenced_types.get(ref_name)
        if built is not None and id(built) in _schema_conversion.get().def_types:
            return built
        return GenericTypeExpr(base='dict', args=[SimpleTypeExpr('str'), _ANY])
    # An alias of another def has only a name to offer.
    return _ANY if '$ref' in ref_schema else None


def _type_to_expr(
    schema_type: str | list[str] | None,
    schema: dict[str, Any],
    defs: dict[str, dict[str, Any]],
    referenced_types: dict[str, TypeSignature],
    tool_name: str,
    path: str,
) -> TypeExpr:
    """Convert a schema type to a TypeExpr."""
    # Simple types — use shared mapping, skip compound types handled below
    if isinstance(schema_type, str) and schema_type in _JSON_SIMPLE_TYPE_TO_PYTHON:
        return SimpleTypeExpr(_JSON_SIMPLE_TYPE_TO_PYTHON[schema_type])

    # Array type
    if schema_type == 'array':
        return _array_to_expr(schema, defs, referenced_types, tool_name, path)

    # Object type
    if schema_type == 'object':
        return _object_to_expr(schema, defs, referenced_types, tool_name, path)

    # Type list (e.g., ['string', 'null'])
    if isinstance(schema_type, list):
        return _type_list_to_expr(schema_type, schema, defs, referenced_types, tool_name, path)

    return _ANY


def _array_to_expr(
    schema: dict[str, Any],
    defs: dict[str, dict[str, Any]],
    referenced_types: dict[str, TypeSignature],
    tool_name: str,
    path: str,
) -> TypeExpr:
    """Convert an array schema to a TypeExpr."""
    items = schema.get('items', {})
    if items:
        # Handle tuple schemas (items as list)
        if isinstance(items, list):
            items_list = cast(list[dict[str, Any]], items)
            item_exprs = [
                _schema_to_type_expr(item, defs, referenced_types, tool_name, f'{path}.{i}')
                for i, item in enumerate(items_list)
            ]
            return GenericTypeExpr(base='tuple', args=item_exprs)
        item_expr = _schema_to_type_expr(cast(dict[str, Any], items), defs, referenced_types, tool_name, f'{path}Item')
        return GenericTypeExpr(base='list', args=[item_expr])
    return GenericTypeExpr(base='list', args=[_ANY])


def _object_to_expr(
    schema: dict[str, Any],
    defs: dict[str, dict[str, Any]],
    referenced_types: dict[str, TypeSignature],
    tool_name: str,
    path: str,
) -> TypeExpr:
    """Convert an object schema to a TypeExpr."""
    if 'properties' in schema:
        if _unnamed_objects.get():
            return GenericTypeExpr(base='dict', args=[SimpleTypeExpr('str'), _ANY])
        # Use `title` from the schema if available and is a valid Python identifier
        # (preserves real class names like `User`), otherwise fall back to a path-based name
        title = schema.get('title')
        td_name = title if title and title.isidentifier() else _path_to_typename(tool_name, path)
        if td_name not in referenced_types:
            _build_and_register_type(td_name, schema, defs, referenced_types, tool_name, path)
        return referenced_types[td_name]
    if 'additionalProperties' in schema:
        additional = schema['additionalProperties']
        if additional is True:
            return GenericTypeExpr(base='dict', args=[SimpleTypeExpr('str'), _ANY])
        if isinstance(additional, dict):
            additional_schema = cast(dict[str, Any], additional)
            value_expr = _schema_to_type_expr(additional_schema, defs, referenced_types, tool_name, f'{path}Value')
            return GenericTypeExpr(base='dict', args=[SimpleTypeExpr('str'), value_expr])
    return GenericTypeExpr(base='dict', args=[SimpleTypeExpr('str'), _ANY])


def _type_list_to_expr(
    schema_type: list[str],
    schema: dict[str, Any],
    defs: dict[str, dict[str, Any]],
    referenced_types: dict[str, TypeSignature],
    tool_name: str,
    path: str,
) -> TypeExpr:
    """Handle type lists like ['string', 'null']."""
    # The annotation says every member is a string, but nothing has validated the schema.
    if _schema_conversion.get().plain_type_lists or not all(isinstance(t, str) for t in schema_type):
        return _type_names_to_expr(schema_type, schema, defs, referenced_types, tool_name, path)
    type_exprs: list[TypeExpr] = []
    # JSON Schema forbids repeated members, but schemas with them reach us. Drop them before converting: converting a
    # repeated `array` or `object` member walks its subschema again, which is exponential in the nesting depth.
    for member in dict.fromkeys(schema_type):
        # `items` and the like are read from the schema that holds the list.
        if member == 'object' and 'properties' in schema:
            type_exprs.append(_object_to_expr(schema, defs, referenced_types, tool_name, path))
        elif member not in ('array', 'object'):
            type_exprs.append(_json_type_to_python(member))
        else:
            token = _unnamed_objects.set(True)
            try:
                type_exprs.append(_type_to_expr(member, schema, defs, referenced_types, tool_name, path))
            finally:
                _unnamed_objects.reset(token)
    return _join_type_list(type_exprs)


def _type_names_to_expr(
    schema_type: list[str],
    schema: dict[str, Any],
    defs: dict[str, dict[str, Any]],
    referenced_types: dict[str, TypeSignature],
    tool_name: str,
    path: str,
) -> TypeExpr:
    """A type list that goes by its type names: one with a non-string member, or in a schema nested too deeply to type.

    An object with `properties` stands alone.
    """
    if 'object' in schema_type and 'properties' in schema:
        base_expr = _type_to_expr('object', schema, defs, referenced_types, tool_name, path)
        if 'null' in schema_type:
            return UnionTypeExpr(members=[base_expr, _NONE])
        return base_expr
    return _join_type_list([_json_type_to_python(t) for t in schema_type])


def _join_type_list(type_exprs: list[TypeExpr]) -> TypeExpr:
    """The union of a type list's converted members, with `None` last when it is one of two."""
    type_exprs = [t for t in type_exprs if str(t)]
    if len(type_exprs) == 2 and any(str(t) == 'None' for t in type_exprs):
        non_none = [t for t in type_exprs if str(t) != 'None'][0]
        return UnionTypeExpr(members=[non_none, _NONE])
    if type_exprs:
        return UnionTypeExpr(members=type_exprs) if len(type_exprs) > 1 else type_exprs[0]
    return _ANY


def _render_expr(expr: TypeExpr) -> str:
    """Render `expr` as `str` does, reusing the text of each union and generic type expression rendered before.

    A union compares the text of its members, so rendering each one from its leaves would take a time that grows
    with the depth times the size of the text. A type expression has one parent, so the text of its parts is dropped
    once the parent has its own, which keeps no more text than the output holds.
    """
    rendered = _schema_conversion.get().rendered
    if (hit := rendered.get(id(expr))) is not None:
        return hit[1]
    if isinstance(expr, GenericTypeExpr):
        parts = expr.args
        text = f'{expr.base}[{", ".join(_render_expr(part) for part in parts)}]'
    elif isinstance(expr, UnionTypeExpr):
        parts = expr.members
        text = ' | '.join(_render_expr(part) for part in parts)
    else:
        return str(expr)
    for part in parts:
        rendered.pop(id(part), None)
    rendered[id(expr)] = (expr, text)
    return text


def _handle_union_schema(
    schemas: list[dict[str, Any] | bool],
    defs: dict[str, dict[str, Any]],
    referenced_types: dict[str, TypeSignature],
    tool_name: str,
    path: str,
) -> TypeExpr:
    """Handle anyOf/oneOf schemas, returning a TypeExpr."""
    type_exprs: list[TypeExpr] = []
    has_null = False

    for s_raw in schemas:
        s = _normalize_schema_node(s_raw)
        if s.get('type') == 'null':
            has_null = True
        else:
            type_exprs.append(_schema_to_type_expr(s, defs, referenced_types, tool_name, path))

    # Deduplicate while preserving order (compare rendered strings)
    seen: set[str] = set()
    unique_exprs: list[TypeExpr] = []
    for expr in type_exprs:
        rendered = _render_expr(expr)
        if rendered not in seen:
            seen.add(rendered)
            unique_exprs.append(expr)
        else:
            _schema_conversion.get().rendered.pop(id(expr), None)

    if has_null:
        unique_exprs.append(_NONE)

    if len(unique_exprs) == 1:
        return unique_exprs[0]
    return UnionTypeExpr(members=unique_exprs)


def _build_and_register_type(
    name: str,
    schema: dict[str, Any],
    defs: dict[str, dict[str, Any]],
    referenced_types: dict[str, TypeSignature],
    tool_name: str,
    path: str,
    *,
    from_def: bool = False,
) -> TypeSignature:
    """Build a TypeSignature, registering a placeholder first to prevent infinite recursion.

    Self-referential schemas (e.g. recursive models) would otherwise cause infinite recursion
    when `_build_type_signature` processes properties that `$ref` back to the same type.

    Returns the completed TypeSignature.
    """
    placeholder = TypeSignature(name=name)
    referenced_types[name] = placeholder
    if from_def:
        # Recorded before the build, so a self-referential def can read its own type.
        _schema_conversion.get().def_types.add(id(placeholder))
    built = _build_type_signature(name, schema, defs, referenced_types, tool_name, path)
    placeholder.fields = built.fields
    placeholder.description = built.description
    return placeholder


def _build_type_signature(
    name: str,
    schema: dict[str, Any],
    defs: dict[str, dict[str, Any]],
    referenced_types: dict[str, TypeSignature],
    tool_name: str,
    path: str,
) -> TypeSignature:
    """Build a TypeSignature from an object schema."""
    properties = schema.get('properties', {})
    required = set(schema.get('required', []))

    fields: dict[str, TypeFieldSignature] = {}

    for prop_name, prop_schema_raw in properties.items():
        prop_schema = _normalize_schema_node(prop_schema_raw)
        prop_path = f'{path}.{prop_name}' if path else prop_name
        type_expr = _schema_to_type_expr(prop_schema, defs, referenced_types, tool_name, prop_path)
        is_required = prop_name in required
        desc = prop_schema.get('description', '') or None

        fields[prop_name] = TypeFieldSignature(
            name=prop_name,
            type=type_expr,
            required=is_required,
            description=desc,
        )

    description = schema.get('description') or None
    return TypeSignature(name=name, description=description, fields=fields)


# =============================================================================
# Deduplication helpers
# =============================================================================


def _types_in(expr: TypeExpr) -> Iterator[TypeSignature]:
    """The types an expression names, without looking inside them."""
    if isinstance(expr, TypeSignature):
        yield expr
    elif isinstance(expr, (GenericTypeExpr, UnionTypeExpr)):
        for child in expr.args if isinstance(expr, GenericTypeExpr) else expr.members:
            yield from _types_in(child)


def _with_nested_types(types: Iterable[TypeSignature]) -> list[TypeSignature]:
    """The given types and every type nested inside them, each once, in the order found."""
    pending = list(types)
    found: dict[int, TypeSignature] = {}
    for type_sig in pending:
        if id(type_sig) not in found:
            found[id(type_sig)] = type_sig
            for f in type_sig.fields.values():
                pending.extend(_types_in(f.type))
    return list(found.values())


def _expr_key(expr: TypeExpr, classes: dict[int, object]) -> object:
    """A comparable form of an expression, with each type in it standing as its structure class."""
    if isinstance(expr, TypeSignature):
        return TypeSignature, classes[id(expr)]
    if isinstance(expr, GenericTypeExpr):
        return (expr.base, *(_expr_key(arg, classes) for arg in expr.args))
    if isinstance(expr, UnionTypeExpr):
        return ('|', *(_expr_key(member, classes) for member in expr.members))
    if isinstance(expr, (SimpleTypeExpr, LiteralTypeExpr)):
        return str(expr)
    assert_never(expr)


def _fields_key(type_sig: TypeSignature, classes: dict[int, object]) -> object:
    return frozenset((name, f.required, _expr_key(f.type, classes)) for name, f in type_sig.fields.items())


def _structure_classes(types: list[TypeSignature]) -> dict[int, object]:
    """Number the types so that two share a number exactly when they have one name and one structure all the way down.

    Starts by grouping types by name, then splits any group whose members' fields differ, counting a nested type by
    its group, until no group splits. Types in a cycle are only ever split by a real difference.
    """
    classes: dict[int, object] = {id(t): t.name for t in types}
    count = len(set(classes.values()))
    while True:
        numbers: dict[object, int] = {}
        classes = {id(t): numbers.setdefault((classes[id(t)], _fields_key(t, classes)), len(numbers)) for t in types}
        if len(numbers) == count:
            return classes
        count = len(numbers)
