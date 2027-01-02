from __future__ import annotations as _annotations

import inspect
from abc import ABC, abstractmethod
from collections.abc import Callable, Container, Iterable, Iterator, Mapping, Sequence
from copy import deepcopy
from dataclasses import dataclass, field
from typing import Any, ClassVar, Literal, NamedTuple, NoReturn, TypeAlias, assert_never, cast
from urllib.parse import unquote

from pydantic import JsonValue

from ._json_schema_keywords import SUBSCHEMA_KEYWORDS, Subschema, iter_subschemas, map_subschemas
from ._utils import capture_class_source, contains_ref
from .exceptions import UserError

JsonSchema = dict[str, Any]
_JsonSchemaNode: TypeAlias = JsonSchema | bool

MAX_INLINED_SCHEMA_VALUES = 250_000
"""The most JSON values inlining a schema's `$ref`s may copy into it.

Each object, array, string, number, boolean and null in a copied definition counts as one value, as the definition
is written: what `transform()` adds to a copy is not counted.
"""


class InlinedSchemaTooLargeError(UserError):
    """A schema whose `$ref`s expand past `MAX_INLINED_SCHEMA_VALUES` once inlined, with `subject` naming it."""

    subject: str
    """What the schema belongs to, as the message names it."""
    remedy: str
    """What the message suggests doing about it."""

    def __init__(self, subject: str, remedy: str = 'Refer to large definitions from fewer places.'):
        self.subject = subject
        self.remedy = remedy
        super().__init__(
            f'{subject} is too large: its `$ref`s expand to more than {MAX_INLINED_SCHEMA_VALUES:,} JSON values. {remedy}'
        )

    def __reduce__(self) -> tuple[type[InlinedSchemaTooLargeError], tuple[str, str]]:
        return self.__class__, (self.subject, self.remedy)


@dataclass
class InlinedValues:
    """A count of the JSON values that inlining `$ref`s copies into a schema, which stops at `MAX_INLINED_SCHEMA_VALUES`.

    Every copy of a definition counts in full, so the count is the number of values inlining copies, and passing the
    limit stops the inlining before the rest is built. A string counts as one value, whatever its length.
    """

    subject: str
    """What the schema belongs to, as the error names it."""
    count: int = 0

    def add_copy(self, definition: JsonValue) -> None:
        """Count one copy of `definition`: every JSON value in it."""
        values = 0
        stack = [definition]
        while stack:
            value = stack.pop()
            values += 1
            if self.count + values > MAX_INLINED_SCHEMA_VALUES:
                # Stop as soon as the copy passes the limit: a definition can share one object at many places.
                raise InlinedSchemaTooLargeError(self.subject)
            if isinstance(value, dict):
                stack.extend(value.values())
            elif isinstance(value, list):
                stack.extend(value)
        self.add(values)

    def add(self, values: int) -> None:
        """Count `values` more JSON values, as another copy of a definition counted before adds."""
        self.count += values
        if self.count > MAX_INLINED_SCHEMA_VALUES:
            raise InlinedSchemaTooLargeError(self.subject)


def _is_type_value(value: Any) -> bool:
    return isinstance(value, str) or (
        isinstance(value, list | tuple) and all(isinstance(t, str) for t in cast(Sequence[Any], value))
    )


def _is_integer(value: Any) -> bool:
    # Since draft 6, a number with a zero fractional part is an integer, as JSON text like `2.0` parses to a float.
    return (isinstance(value, int) and not isinstance(value, bool)) or (isinstance(value, float) and value.is_integer())


def _is_sequence(value: Any) -> bool:
    # A tuple serializes as a JSON array, and every reader treats these as sequences.
    return isinstance(value, list | tuple)


# The keywords the walker and the provider `transform()`s read.
# Tool schemas that come from outside Pydantic AI (`Tool.from_schema`, `ExternalToolset`, MCP `inputSchema`,
# AG-UI frontend tools) are plain dicts, so a node that is not a schema can reach the walker. `_check_schema_shape`
# checks these keywords and nothing more: keywords not listed here are passed through to the provider untouched,
# so provider extensions are unaffected. If a transformer starts reading a new keyword, add it here.
_CHECKED_SUBSCHEMA_KEYWORDS = (
    'additionalProperties',
    'items',
    'propertyNames',
    'contains',
    'properties',
    'patternProperties',
    '$defs',
    'prefixItems',
    'allOf',
    'anyOf',
    'oneOf',
)
"""The `SUBSCHEMA_KEYWORDS` the transformers read, each checked for the shape the table gives it."""
_VALUE_KEYWORDS: dict[str, tuple[Callable[[Any], bool], str]] = {
    # keyword: (is the value well-formed, what a well-formed value is)
    '$ref': (lambda value: isinstance(value, str), 'must be a string'),
    'type': (_is_type_value, 'must be a string or a list of strings'),
    'required': (_is_sequence, 'must be a list'),
    'enum': (_is_sequence, 'must be a list'),
    'minItems': (_is_integer, 'must be an integer'),
}
"""Keywords whose value the transformers interpret."""


def _invalid_schema(path: str, what: str, value: Any) -> NoReturn:
    raise UserError(f'Invalid JSON Schema at `{path or "<root>"}`: {what}, got {value!r}')


def _check_schema_shape(node: Any, path: str = '') -> None:
    """Raise `UserError` naming the offending node if `node` is not shaped like the JSON Schema the transformers read."""
    # Draft 2020-12, section 4.3: "A JSON Schema MUST be an object or a boolean."
    if isinstance(node, bool):
        return
    if not isinstance(node, dict):
        _invalid_schema(path, 'a schema must be an object or a boolean', node)
    schema = cast(dict[str, Any], node)
    prefix = f'{path}.' if path else ''

    for key in _CHECKED_SUBSCHEMA_KEYWORDS:
        # `None` is skipped like an absent key, as the walker and OpenAI's `transform()` do.
        if (value := schema.get(key)) is None:
            continue
        match shape := SUBSCHEMA_KEYWORDS[key]:
            case 'schema' | 'schema_or_list':
                _check_subschema(value, f'{prefix}{key}', allow_list=shape == 'schema_or_list')
            case 'schema_map':
                _check_schema_container(key, dict, value, f'{prefix}{key}')
            case 'schema_list':
                _check_schema_container(key, list, value, f'{prefix}{key}')
            case _:
                assert_never(shape)
    for key, (is_well_formed, what) in _VALUE_KEYWORDS.items():
        if (value := schema.get(key)) is not None and not is_well_formed(value):
            _invalid_schema(f'{prefix}{key}', f'`{key}` {what}', value)


def _check_subschema(value: Any, path: str, *, allow_list: bool) -> None:
    """Check a keyword whose value is a schema; `items` may also be a list of schemas (draft 4 to 2019-09 tuples)."""
    if allow_list and isinstance(value, list):
        for index, member in enumerate(cast(list[Any], value)):
            _check_schema_shape(member, f'{path}.{index}')
    else:
        _check_schema_shape(value, path)


def _check_schema_container(key: str, container: type[dict[str, Any]] | type[list[Any]], value: Any, path: str) -> None:
    """Check a keyword whose value is an object or a list of schemas."""
    # A tuple of schemas worked before this check existed: the walker iterates it like a list.
    if not (isinstance(value, container) or (container is list and isinstance(value, tuple))):
        kind = 'an object' if container is dict else 'a list'
        _invalid_schema(path, f'`{key}` must be {kind} of schemas', value)
    members: Iterable[tuple[str | int, Any]] = (
        cast(dict[str, Any], value).items() if isinstance(value, dict) else enumerate(cast(Sequence[Any], value))
    )
    for name, member in members:
        _check_schema_shape(member, f'{path}.{name}')


def _unescape_json_pointer_token(token: str) -> str:
    """A reference token of a local JSON-pointer `$ref` (RFC 6901) with its `~1` and `~0` escapes decoded."""
    return token.replace('~1', '/').replace('~0', '~')


def percent_decode_json_pointer_token(token: str) -> str:
    """A reference token of a local JSON-pointer `$ref` (RFC 6901), percent-decoded and then unescaped.

    A `$ref` is a URI, so RFC 6901 section 6 percent-encodes its token. Providers match a `$ref` to a name as written,
    so callers try the token as written first and use this only when no name matches it: a `$ref` that spells a
    name's `%XX` literally keeps resolving. The pointer is split on `/` before its tokens are decoded, so that `%2F`
    stays part of a member name, as it does in a `$defs` name `definition_key()` decodes whole.
    """
    try:
        return _unescape_json_pointer_token(unquote(token, errors='strict'))
    except UnicodeDecodeError:
        # `%XX` bytes that are not UTF-8 name no member: the token is read as written.
        return _unescape_json_pointer_token(token)


def _array_index(token: str, length: int) -> int | None:
    """The index `token` names in an array of `length`, if it is a canonical RFC 6901 array index.

    Canonical means ASCII digits with no leading zero, as `str(index)` writes it. Testing membership in
    `map(str, range(length))` instead would build or scan a string per element; a `$ref` into a large array
    resolves in time independent of the array. The length check runs before `int()` so a token of thousands
    of digits names nothing instead of hitting `int()`'s conversion limit.
    """
    if not token.isascii() or not token.isdigit() or len(token) > len(str(length)):
        return None
    index = int(token)
    return index if index < length and str(index) == token else None


def _json_pointer_path(ref: str) -> str:
    """The dotted path an error names for a local JSON pointer, with its `~1` and `~0` escapes decoded."""
    return '.'.join(_unescape_json_pointer_token(token) for token in ref.split('/')[1:])


def resolve_json_pointer(schema: JsonSchema, ref: str, *, as_written: bool = False) -> _JsonSchemaNode | None:
    """The schema a local JSON-pointer `$ref` (RFC 6901) like `#/properties/from` points at, if any.

    Not every producer collects shared subschemas into `$defs`: `zod-to-json-schema`, which the MCP
    TypeScript SDK uses, points a reused subschema at its first occurrence instead.

    A token that names no member as written is retried with its `%XX` escapes decoded. `as_written` turns that retry
    off, for checking a `$ref` that a provider will match to a name exactly as spelled.
    """
    if ref != '#' and not ref.startswith('#/'):
        return None
    node: JsonValue = schema
    for raw_token in ref.split('/')[1:]:
        token = _unescape_json_pointer_token(raw_token)
        if isinstance(node, dict):
            if token not in node and not as_written:
                token = percent_decode_json_pointer_token(raw_token)
            node = node.get(token)
        elif isinstance(node, list) and (
            (index := _array_index(token, len(node))) is not None
            or (
                not as_written
                and (index := _array_index(percent_decode_json_pointer_token(raw_token), len(node))) is not None
            )
        ):
            node = node[index]
        else:
            node = None
    return node if isinstance(node, dict | bool) else None


def definition_key(ref: str, names: Container[str]) -> str:
    """The name in `names` that a `$ref` like `#/$defs/Model` points at.

    The name as written (its `~1` and `~0` escapes decoded), if `names` has it. Otherwise the name with its `%XX`
    escapes decoded, if `names` has that. Otherwise the name as written, which names the `$ref` in the error for a
    dangling one.
    """
    token = ref.removeprefix('#/$defs/')
    name = _unescape_json_pointer_token(token)
    if name in names or token == ref or '/' in token:
        # As written: a name that exists, a `$ref` that is not into `$defs`, or a pointer past the name.
        return name
    decoded = percent_decode_json_pointer_token(token)
    return decoded if decoded in names else name


def definition_refs(schema: Subschema) -> Iterator[str]:
    """Each `$ref` into `$defs` in `schema` or a subschema under it, skipping a `$ref` in data like `examples`."""
    pending: list[Subschema] = [schema]
    while pending:
        node = pending.pop()
        if isinstance(node, dict):
            if isinstance(ref := node.get('$ref'), str) and ref.startswith('#/$defs/'):
                yield ref
            pending.extend(iter_subschemas(node))


def merge_definition(definition: _JsonSchemaNode, siblings: JsonSchema) -> JsonSchema:
    """A copy of `definition` with the other keywords of a `$ref` to it merged over it, as inlining the `$ref` does."""
    if isinstance(definition, bool):
        # A false definition must reject even when a sibling supplies its own `not`.
        schema = deepcopy(siblings)
        if not definition:
            schema['not'] = {}
        return schema
    return {**deepcopy(definition), **siblings}


@dataclass
class UnwalkedRefWriter:
    """Replaces each `$defs` `$ref` under a keyword the walk doesn't enter by the definition it points at, as written.

    `JsonSchemaTransformer` leaves `not`, `if`/`then`/`else`, `dependentSchemas` and every other keyword outside
    `WALKED_KEYWORDS` as written, so inlining drops `$defs` without reaching a `$ref` there. The `$ref`'s other keywords
    are merged over the definition, as inlining merges them, and `transform()` doesn't run on it, as it doesn't on
    anything else written there. A `$ref` that leads back into a definition it is already inside stays, as a recursive
    one does where the walk inlines, and `kept` names the definition. So does a `$ref` to a definition in `stay`, or
    into one, with its other keywords.
    """

    WALKED_KEYWORDS: ClassVar[frozenset[str]] = frozenset(
        (
            'properties',
            'additionalProperties',
            'patternProperties',
            'propertyNames',
            'prefixItems',
            'items',
            'contains',
            'allOf',
            'anyOf',
            'oneOf',
        )
    )
    """The `SUBSCHEMA_KEYWORDS` the walk enters, on a schema of the type they apply to; the root `$defs` aside."""

    schema: JsonSchema
    """The schema as given, which a JSON pointer `$ref` into `$defs` resolves against."""
    defs: Mapping[str, _JsonSchemaNode]
    inlined: InlinedValues
    """The count each written-out definition adds to, like a definition the walk inlines."""
    stay: frozenset[str] = frozenset()
    """The definitions the output already keeps, when every `$ref` under a keyword the walk doesn't enter resolves."""
    kept: list[str] = field(default_factory=list[str])
    """The definitions a `$ref` that stays points at, in the order they're found."""
    wrote_out: bool = False
    aliased: bool = False
    """Whether a definition is also kept as written under a name of its own, beside the walk's transformed copy."""

    @classmethod
    def map_refs(cls, node: JsonSchema, func: Callable[[str], str], *, unwalked: bool) -> JsonSchema:
        """`node` with `func` applied to each `$defs` `$ref` under a keyword the walk doesn't enter.

        `unwalked` says whether `node` itself is under one.
        """
        mapped = map_subschemas(
            node,
            lambda keyword, member: (
                member
                if isinstance(member, bool)
                else cls.map_refs(
                    member, func, unwalked=unwalked or (keyword != '$defs' and keyword not in cls.WALKED_KEYWORDS)
                )
            ),
        )
        if unwalked and isinstance(ref := mapped.get('$ref'), str) and ref.startswith('#/$defs/'):
            return {**mapped, '$ref': func(ref)}
        return mapped

    def write_out(self, node: JsonSchema, *, unwalked: bool, stack: tuple[str, ...] = ()) -> JsonSchema:
        """`node` with each `$defs` `$ref` under a keyword the walk doesn't enter written out.

        `unwalked` says whether `node` itself is under one, and `stack` holds the definitions it is inside.
        """
        if unwalked and (written := self._write_out_ref(node, stack)) is not None:
            return written
        return map_subschemas(
            node,
            lambda keyword, member: (
                member
                if isinstance(member, bool)
                else self.write_out(member, unwalked=unwalked or keyword not in self.WALKED_KEYWORDS, stack=stack)
            ),
        )

    def _write_out_ref(self, node: JsonSchema, stack: tuple[str, ...]) -> JsonSchema | None:
        """`node` with its `$ref` replaced by what it points at in `$defs`, or `None` when the `$ref` stays."""
        ref = node.get('$ref')
        if not isinstance(ref, str) or not ref.startswith('#/$defs/'):
            return None
        name = definition_key(ref, self.defs)
        # The second segment is the definition, also in a JSON pointer that goes on into it.
        stays = bool(self.stay) and definition_key('#/$defs/' + ref.split('/')[2], self.defs) in self.stay
        if name in self.defs:
            key, target = name, self.defs[name]
        elif (pointed := resolve_json_pointer(self.schema, ref)) is not None:
            key, target = ref, pointed
        else:
            return None
        if stays or key in stack:
            # A JSON pointer that closes a cycle stays pointing at nothing: only a whole definition can be kept.
            if key == name and name not in self.kept:
                self.kept.append(name)
            return None
        merged = merge_definition(target, {k: v for k, v in node.items() if k != '$ref'})
        self.inlined.add_copy(merged)
        self.wrote_out = True
        return self.write_out(merged, unwalked=True, stack=(*stack, key))


class UseEnumMemberDocstrings:
    """Mix into an `Enum` to describe each of its members by the docstring written under it.

    This is the enum counterpart to `model_config = ConfigDict(use_attribute_docstrings=True)` on a Pydantic
    model, which is how a model's fields get their docstrings as descriptions. With it, the enum is described
    to the model as `anyOf` of `const`s carrying those docstrings as descriptions, rather than as a bare list
    of values, so the model can tell similar options apart. Without it the docstrings are ignored and the
    schema is unchanged.

    The two are expressed differently because an `Enum` has no `model_config` to carry a flag, and cannot carry
    a plain class attribute either — annotated or not, any assigned value becomes a member. A base class is the
    only marker left, so mix it in ahead of `str`, `int` or `Enum`:
    `class Urgency(UseEnumMemberDocstrings, str, Enum)`. It changes nothing else about the enum: its members,
    their values, and their `str`/`int` behaviour are exactly what they would be without it.

    The docstrings are read from the enum's source. In a notebook or IPython session, where `inspect.getsource`
    cannot find a class, they are read from the cell the enum was defined in. An enum built by calling an opted-in
    enum class (`Priority('Urgency', {...})`) has no source, so it is described by its values alone, with an
    [`EnumDocstringsUnavailableWarning`][pydantic_ai.exceptions.EnumDocstringsUnavailableWarning].

    See [enum options](../tools.md#enum-options) for an example.
    """

    def __init_subclass__(cls, **kwargs: Any) -> None:
        super().__init_subclass__(**kwargs)
        # The cell a notebook class was defined in can only be found while the `class` statement is running.
        capture_class_source(cls, inspect.currentframe())


class UseAsRubric(UseEnumMemberDocstrings):
    """Mix into an `IntEnum` of whole-number levels to say they are a rubric: ordered levels on one scale, each described by the docstring written under it.

    A [decision model](../models/decision.md) scores a rubric along its levels, where it picks one of a set of
    options that have no order. Whole numbers are options by default, so a rubric is spelled out: this does it for
    an enum written in source, and [`Rubric()`][pydantic_ai.output.Rubric] for levels built at run time.
    It implies [`UseEnumMemberDocstrings`][pydantic_ai.UseEnumMemberDocstrings], so one base is enough:
    `class Impact(UseAsRubric, IntEnum)`.

    The levels are the members' values, which are whole numbers with no gaps between the lowest and the
    highest, so a scale that starts at 1 keeps its numbers. The schema says it as plain JSON Schema: the enum's
    lowest and highest values are also its `minimum` and `maximum`.

    Members that are not whole numbers, a gap, a single level, or a member without a docstring are a
    [`UserError`][pydantic_ai.exceptions.UserError] when the schema is built, for any model. A decision model also
    refuses a rubric with more levels than it scores, or one made optional, rather than asking it as a pick-one.
    """


class _WalkedDef(NamedTuple):
    """A walked definition, cached by `JsonSchemaTransformer._copy_walked_def`."""

    schema: JsonSchema
    values: int
    """How many JSON values the walk counted."""
    transform_changes: int
    """How many nodes `transform()` changed."""


@dataclass(init=False)
class JsonSchemaTransformer(ABC):
    """Walks a JSON schema, applying transformations to it at each level.

    The transformer is called during a model's prepare_request() step to build the JSON schema
    before it is sent to the model provider.

    Note: We may eventually want to rework tools to build the JSON schema from the type directly, using a subclass of
    pydantic.json_schema.GenerateJsonSchema, rather than making use of this machinery.
    """

    _ANNOTATION_KEYWORDS: ClassVar[frozenset[str]] = frozenset(('title', '$comment', 'examples', 'discriminator'))
    """Keywords `_snapshot` leaves out, so a change to one alone doesn't count as a change by `transform()`."""

    def __init__(
        self,
        schema: JsonSchema,
        *,
        strict: bool | None = None,
        prefer_inlined_defs: bool = False,
        simplify_nullable_unions: bool = False,
    ):
        _check_schema_shape(schema)
        self.schema = schema

        self.strict = strict
        """The `strict` parameter forces the conversion of the original JSON schema (`self.schema`) of a `ToolDefinition` or `OutputObjectDefinition` to a format supported by the model provider.

        The "strict mode" offered by model providers ensures that the model's output adheres closely to the defined schema. However, not all model providers offer it, and their support for various schema features may differ. For example, a model provider's required schema may not support certain validation constraints like `minLength` or `pattern`.
        """
        self.is_strict_compatible = True
        """Whether the schema is compatible with strict mode.

        This value is used to set `ToolDefinition.strict` or `OutputObjectDefinition.strict` when their values are `None`.
        """
        self.prefer_inlined_defs = prefer_inlined_defs
        self.simplify_nullable_unions = simplify_nullable_unions

        self.defs: dict[str, _JsonSchemaNode] = deepcopy(self.schema.get('$defs', {}))
        self.refs_stack: list[str] = []
        self.recursive_refs: set[str] = set[str]()
        self._walked_defs: dict[str, _WalkedDef] = {}
        self._transform_changes = 0
        """How many nodes `transform()` changed, counted during `walk()`'s second pass."""
        self._inlined = InlinedValues('JSON schema')
        self._unwalked_ref_writer: UnwalkedRefWriter | None = None
        """Set during `walk()`'s second pass, which writes out each definition the walk reaches as it reaches it."""

    @abstractmethod
    def transform(self, schema: JsonSchema) -> JsonSchema:
        """Make changes to the schema."""
        return schema

    def walk(self) -> JsonSchema:
        self._inlined.count = 0
        walked = self._walk_schema()
        if self.prefer_inlined_defs:
            dangling = any(
                resolve_json_pointer(walked, ref, as_written=True) is None for ref in definition_refs(walked)
            )
            if dangling or self._has_unwalked_ref_to_recursive_definition(walked):
                walked = self._walk_with_unwalked_refs_written_out(walked, dangling=dangling)
            self._add_percent_spelled_definitions(walked)
        return walked

    def _walk_schema(self) -> JsonSchema:
        """One pass of `walk()` over `self.schema`."""
        schema = deepcopy(self.schema)

        self.recursive_refs.clear()
        self._walked_defs.clear()

        # First, handle everything but $defs:
        schema.pop('$defs', None)
        handled = self._handle(schema)
        assert not isinstance(handled, bool)

        if not self.prefer_inlined_defs and self.defs:
            handled['$defs'] = {k: self._handle(v) for k, v in self.defs.items()}
            return handled

        # Only these definitions survive inlining. `discriminator.mapping` keeps its entries for the others, although
        # their definitions are gone, because each variant of a Pydantic union keeps its own tag.
        defs = {key: self._copy_walked_def(key) for key in self.recursive_refs}
        if (writer := self._unwalked_ref_writer) is not None and writer.kept:
            handled = self._add_kept_definitions(writer, defs, handled)
        if not defs:
            return handled

        # If we are preferring inlined defs and there are recursive refs, we _have_ to use a $defs+$ref structure
        root_ref, root_key = self._root_ref_and_key(defs, handled)
        defs[root_key] = handled
        return {'$defs': defs, '$ref': root_ref or f'#/$defs/{root_key}'}

    def _add_kept_definitions(
        self, writer: UnwalkedRefWriter, defs: dict[str, JsonSchema], handled: JsonSchema
    ) -> JsonSchema:
        """Add to `defs` each definition `writer` kept that's referred to, and return the walked root, `handled`.

        Where one needs a name of its own, the `$ref`s under keywords the walk doesn't enter are pointed at it, in
        `defs` and `handled` too.
        """
        # Each kept definition, written out the same way, keeping the `$ref`s that lead back into it.
        kept: dict[str, JsonSchema] = {}
        # `write_out` adds each definition it keeps to `writer.kept`, and the loop reaches those too.
        for name in writer.kept:
            definition = merge_definition(writer.defs[name], {})
            writer.inlined.add_copy(definition)
            kept[name] = writer.write_out(definition, unwalked=True, stack=(name,))
        if writer.stay and (aliases := self._as_written_aliases(defs, kept)):
            writer.aliased = True

            def repoint(ref: str) -> str:
                if (alias := aliases.get(definition_key(ref, self.defs))) is None:
                    return ref
                return '#/$defs/' + alias.replace('~', '~0').replace('/', '~1')

            handled = writer.map_refs(handled, repoint, unwalked=False)
            defs.update({name: writer.map_refs(schema, repoint, unwalked=False) for name, schema in defs.items()})
            kept = {
                aliases.get(name, name): writer.map_refs(schema, repoint, unwalked=True)
                for name, schema in kept.items()
            }
        self._add_referenced_definitions(defs, handled, kept)
        return handled

    def _has_unwalked_ref_to_recursive_definition(self, walked: JsonSchema) -> bool:
        """Whether a `$ref` under a keyword the walk doesn't enter points at a definition `walked` keeps transformed."""
        if not self.recursive_refs:
            return False
        # A loop rather than recursion: the walk got through `walked`, so checking it must not raise `RecursionError`.
        pending: list[tuple[Subschema, bool]] = [(walked, False)]
        while pending:
            node, unwalked = pending.pop()
            if isinstance(node, bool):
                continue
            ref = node.get('$ref')
            if (
                unwalked
                and isinstance(ref, str)
                and ref.startswith('#/$defs/')
                and definition_key(ref, self.defs) in self.recursive_refs
            ):
                return True
            for keyword in node.keys() & SUBSCHEMA_KEYWORDS.keys():
                member_unwalked = unwalked or (keyword != '$defs' and keyword not in UnwalkedRefWriter.WALKED_KEYWORDS)
                pending.extend((member, member_unwalked) for member in iter_subschemas(node, (keyword,)))
        return False

    def _as_written_aliases(self, defs: Mapping[str, JsonSchema], kept: Iterable[str]) -> dict[str, str]:
        """A name for each as-written definition in `kept` that can't share the transformed one's in `defs`.

        That is one `transform()` changed, or whose transformed copy `$ref`s, directly or through others, one it changed.
        The name is `<name>_as_written`, numbered from `_2` where it's taken.
        """
        differing = {name for name in defs if self._walked_defs[name].transform_changes}
        # A transformed copy that `$ref`s a changed definition instead of inlining it counts none of its changes.
        referrers: dict[str, list[str]] = {}
        for name, schema in defs.items():
            for ref in definition_refs(schema):
                referrers.setdefault(definition_key(ref, self.defs), []).append(name)
        pending = list(differing)
        while pending:
            leading = set(referrers.get(pending.pop(), ())) - differing
            differing |= leading
            pending.extend(leading)
        aliases: dict[str, str] = {}
        taken: set[str] = set()
        suffixes: dict[str, int] = {}
        for name in kept:
            if name in differing:
                # A `%` would let the `$ref` to the alias decode to the name of another definition.
                alias = base = f'{name.replace("%", "_")}_as_written'
                suffix = suffixes.get(base, 2)
                while alias in self.defs or alias in taken:
                    alias = f'{base}_{suffix}'
                    suffix += 1
                suffixes[base] = suffix
                aliases[name] = alias
                taken.add(alias)
        return aliases

    def _root_ref_and_key(self, defs: Mapping[str, JsonSchema], handled: JsonSchema) -> tuple[str | None, str]:
        """The root `$ref` the output keeps, if any, and the `$defs` key the walked root goes under.

        We try to use whatever the original root key was, but if it is already in use, we modify it to avoid
        collisions. A name is in use too when a `$ref` in `defs` or `handled` names a definition of the input, or
        spells one percent-encoded, so that the `$ref` doesn't bind to the root.
        """
        root_ref = self.schema.get('$ref')
        root_key = None if root_ref is None else definition_key(root_ref, self.defs)
        if root_key is not None and root_key in defs and root_key not in self.recursive_refs:
            # The root `$ref`s a definition kept as written, which a `$ref` under a keyword the walk doesn't enter
            # points at, so the walked root goes under a name of its own.
            root_ref = None
        if root_key is None or root_ref is None:
            root_key = self.schema.get('title', 'root') if root_key is None else root_key
            schemas = [handled, *defs.values()]
            taken = {name for pair in self._percent_spelled_refs(schemas) for name in pair} | {
                name
                for schema in schemas
                for ref in definition_refs(schema)
                # The second segment is the name, also in a JSON pointer that goes on into the definition.
                if (name := definition_key('#/$defs/' + ref.split('/')[2], self.defs)) in self.defs
            }
            while root_key in defs or root_key in taken:
                # Modify the root key until it is not already in use
                root_key = f'{root_key}_root'
        return root_ref, root_key

    def _walk_with_unwalked_refs_written_out(self, walked: JsonSchema, *, dangling: bool) -> JsonSchema:
        """`walk()`'s second pass, over the `$ref`s into `$defs` under keywords the walk doesn't enter.

        It runs when the first pass, `walked`, leaves a `$ref` dangling, or leaves such a `$ref` pointing at a recursive
        definition.

        Where a `$ref` dangles, each `$defs` `$ref` under a keyword the walk doesn't enter is written out in place by
        `UnwalkedRefWriter`: in the schema before the walk, and in each definition as the walk reaches it. A recursive
        one stays, and the definition it points at goes under `$defs`.

        Where none dangles, each of those `$ref`s stays with its other keywords. `walked` is kept unless `transform()`
        changed the definition one points at, or one that leads to, in which case the definition as written goes under
        `$defs` under a name of its own and the `$ref` points there.

        Writing out counts toward `MAX_INLINED_SCHEMA_VALUES` like
        inlining does. A schema whose writing out passes that limit, or raises `RecursionError` on a long chain of
        definitions, keeps `walked`, which the first pass produced without raising. Any other raise propagates.
        """
        schema = self.schema
        recursive_refs, is_strict_compatible = set(self.recursive_refs), self.is_strict_compatible
        inlined_values = self._inlined.count
        stay = frozenset[str]() if dangling else frozenset(recursive_refs)
        self._unwalked_ref_writer = writer = UnwalkedRefWriter(schema, self.defs, self._inlined, stay=stay)
        self._inlined.count = 0
        try:
            # This also records in `writer.kept` each definition a `$ref` that stays points at.
            written = writer.write_out({k: v for k, v in schema.items() if k != '$defs'}, unwalked=False)
            # Otherwise `self.schema` stays the input, as `transform()` may read it.
            if dangling:
                self.schema = written
            rewalked = self._walk_schema()
        # The value limit's `UserError`, or a `RecursionError` on a long chain of definitions the first pass never
        # entered: the second pass must not fail a schema the first one walked.
        except (UserError, RecursionError):
            self.recursive_refs, self.is_strict_compatible = recursive_refs, is_strict_compatible
            self.refs_stack.clear()
            self._inlined.count = inlined_values
            return walked
        finally:
            self.schema, self._unwalked_ref_writer = schema, None
        changed = (writer.wrote_out or bool(writer.kept)) if dangling else writer.aliased
        return rewalked if changed else walked

    def _percent_spelled_refs(self, schemas: Iterable[JsonSchema]) -> Iterator[tuple[str, str]]:
        """Each `$ref` in `schemas` that names a definition only once percent-decoded, as (spelling, name).

        A `~0` or `~1` escape is left out: providers that match names as written don't decode it, so no name serves it.
        """
        for schema in schemas:
            for ref in definition_refs(schema):
                spelling = ref.removeprefix('#/$defs/')
                if '~' not in spelling and '/' not in spelling:
                    if (name := definition_key(ref, self.defs)) != spelling:
                        yield spelling, name

    def _add_percent_spelled_definitions(self, walked: JsonSchema) -> None:
        """Copy each definition in `walked` under every percent-encoded spelling a `$ref` left in it uses.

        Providers match a `$ref` to a name as written, and a `$ref` is sent as written. The copies count toward
        `MAX_INLINED_SCHEMA_VALUES`; when they would pass it, `walked` stays as it is rather than raising.
        """
        defs: dict[str, JsonSchema] = walked.get('$defs', {})
        missing = {
            spelling: name
            for spelling, name in self._percent_spelled_refs([walked])
            if spelling not in defs and name in defs
        }
        try:
            for name in missing.values():
                self._inlined.add_copy(defs[name])
        except InlinedSchemaTooLargeError:
            return
        defs.update({spelling: deepcopy(defs[name]) for spelling, name in missing.items()})

    def _add_referenced_definitions(
        self, defs: dict[str, JsonSchema], handled: JsonSchema, kept: Mapping[str, JsonSchema]
    ) -> None:
        """Add to `defs` each `kept` definition the walked schema `handled` or another added definition refers to."""
        pending: list[JsonSchema] = [handled, *defs.values()]
        while pending:
            for ref in definition_refs(pending.pop()):
                if (name := definition_key(ref, self.defs)) in kept and name not in defs:
                    defs[name] = kept[name]
                    pending.append(kept[name])

    def _handle(self, schema: _JsonSchemaNode) -> _JsonSchemaNode:
        if isinstance(schema, bool):
            return schema

        if (
            self.prefer_inlined_defs
            and (ref := schema.get('$ref'))
            and (inlined := self._inlined_ref(schema, ref)) is not None
        ):
            return inlined

        # Handle the schema based on its type / structure. Object and array keywords are only walked when `type` is
        # exactly `'object'` or `'array'` respectively, not when it's absent or a list like `['object', 'null']`:
        # walking them there would reshape subtrees that otherwise pass through unchanged, collapsing their
        # single-member unions and running `transform()` on them, and an inlining transformer would raise `UserError`
        # on a `$ref` it can't resolve.
        type_ = schema.get('type')
        match type_:
            case 'object':
                schema = self._handle_object(schema)
            case 'array':
                schema = self._handle_array(schema)
            case None:
                schema = self._handle_union(schema, 'allOf')
                schema = self._handle_union(schema, 'anyOf')
                schema = self._handle_union(schema, 'oneOf')
            case _:
                pass

        if type_ is not None:
            for union_kind in ('allOf', 'anyOf', 'oneOf'):
                if members := schema.get(union_kind):
                    schema[union_kind] = [self._handle(member) for member in members]
        # Apply the base transform
        return self._transform_counting_changes(schema)

    @staticmethod
    def _snapshot(schema: JsonSchema) -> dict[str, object]:
        """`schema` with its containers and direct subschemas copied, and everything below them shared.

        Comparing two of these stops at the shared objects, which compare by identity, so it doesn't grow with the depth.
        The `_ANNOTATION_KEYWORDS` of `schema` and its direct subschemas are left out.
        """
        annotations = JsonSchemaTransformer._ANNOTATION_KEYWORDS
        copied: dict[str, object] = {
            key: value.copy() if isinstance(value, dict | list) else value
            for key, value in schema.items()
            if key not in annotations
        }
        return map_subschemas(
            copied,
            lambda _, member: (
                member
                if isinstance(member, bool)
                else {key: value for key, value in member.items() if key not in annotations}
            ),
        )

    def _transform_counting_changes(self, schema: JsonSchema) -> JsonSchema:
        """`transform()`, counting in `_transform_changes` a node it changed, where `walk()` needs the count.

        Comparing with a deep copy would cost the whole subtree at every node, so only what `_snapshot` copies is
        compared as values. An in-place change further down, which no built-in transformer makes, isn't counted.
        """
        if (writer := self._unwalked_ref_writer) is None or not writer.stay:
            return self.transform(schema)
        before = self._snapshot(schema)
        transformed = self.transform(schema)
        if self._snapshot(transformed) != before:
            self._transform_changes += 1
        return transformed

    def _inlined_ref(self, schema: JsonSchema, ref: str) -> JsonSchema | None:
        """The walked definition `ref` points at, with the other keywords of `schema` merged over it.

        `None` when the `$ref` stays, as a recursive one does.
        """
        # Only a definition name is looked up here; other pointers are resolved by `resolve_json_pointer()`.
        key = definition_key(ref, self.defs) if ref.startswith('#/$defs/') else ref
        if key in self.refs_stack:
            if key not in self.defs:
                # Only a `$defs` name can stay a `$ref` once the schema around it is inlined.
                raise UserError(f'Recursive JSON pointer `$ref` {key!r} is not supported when inlining definitions')
            # A recursive ref can't be unpacked; `walk()` emits the definition and the `$ref` stays put.
            self.recursive_refs.add(key)
        elif key not in self.recursive_refs:
            # Keywords sitting alongside the `$ref` (e.g. a field-level `description`
            # or `default`) are part of the field's own schema and must survive
            # inlining, so merge them over the referenced definition.
            if siblings := {k: v for k, v in schema.items() if k != '$ref'}:
                # `transform()` sees the merged schema, so the result is specific to this reference
                # site and can't come from (or go into) the shared walked-definition cache.
                return self._walk_def(key, siblings)
            return self._copy_walked_def(key)
        return None

    def _copy_walked_def(self, key: str) -> JsonSchema:
        """A copy of the definition `key` refers to, walked once per transformer and cached.

        Inlining a definition means walking its whole subtree at every reference site, and the result
        is the same at each of them, so the walk is done once and callers get a `deepcopy` of it. This
        also keeps the inlined copies independent of each other: the walk transforms schemas in place,
        so handing out the same object at multiple sites would let each site corrupt the next.

        The cache keeps how many JSON values the walk counted, so each later copy counts as that many again, and how
        many nodes `transform()` changed, so a definition that copies this one counts them too.
        """
        if (cached := self._walked_defs.get(key)) is None:
            start, changes_start = self._inlined.count, self._transform_changes
            walked = self._walk_def(key, {})
            self._walked_defs[key] = _WalkedDef(
                walked, self._inlined.count - start, self._transform_changes - changes_start
            )
        else:
            walked = cached.schema
            self._inlined.add(cached.values)
            self._transform_changes += cached.transform_changes
        return deepcopy(walked)

    def _walk_def(self, key: str, siblings: JsonSchema) -> JsonSchema:
        """Walk the definition `key` refers to, with `$ref` sibling keywords merged over it.

        `key` is a `$defs` name, or else a local JSON pointer (RFC 6901) into the original schema. The merged
        definition counts toward `MAX_INLINED_SCHEMA_VALUES` before it is walked, and so does each definition the
        walk copies into it.
        """
        def_schema = self.defs.get(key)
        written_out = None
        if def_schema is None:
            def_schema = resolve_json_pointer(self.schema, key)
            # A pointer can reach nodes the up-front check doesn't visit, like draft-07 `definitions`.
            if def_schema is not None:
                _check_schema_shape(def_schema, _json_pointer_path(key))
        elif self._unwalked_ref_writer is not None and isinstance(def_schema, dict):
            written_out = self._unwalked_ref_writer.write_out(def_schema, unwalked=False, stack=(key,))
        if def_schema is None:
            raise UserError(f'Could not find $ref definition for {key}')

        self.refs_stack.append(key)
        schema = merge_definition(def_schema, siblings)
        # Counted as written: writing it out already counted each copy that added.
        self._inlined.add_copy(schema)
        if written_out is not None:
            schema = merge_definition(written_out, siblings)
        walked = self._handle(schema)
        self.refs_stack.pop()

        assert not isinstance(walked, bool)
        return walked

    def _handle_object(self, schema: JsonSchema) -> JsonSchema:
        if properties := schema.get('properties'):
            handled_properties = {}
            for key, value in properties.items():
                handled_properties[key] = self._handle(value)
            schema['properties'] = handled_properties

        if (additional_properties := schema.get('additionalProperties')) is not None:
            if isinstance(additional_properties, bool):
                schema['additionalProperties'] = additional_properties
            else:
                schema['additionalProperties'] = self._handle(additional_properties)

        if (pattern_properties := schema.get('patternProperties')) is not None:
            handled_pattern_properties = {}
            for key, value in pattern_properties.items():
                handled_pattern_properties[key] = self._handle(value)
            schema['patternProperties'] = handled_pattern_properties

        if (property_names := schema.get('propertyNames')) is not None and self._walks_keyword_subschema(
            property_names
        ):
            schema['propertyNames'] = self._handle(property_names)

        return schema

    def _handle_array(self, schema: JsonSchema) -> JsonSchema:
        if prefix_items := schema.get('prefixItems'):
            schema['prefixItems'] = [self._handle(item) for item in prefix_items]

        items: _JsonSchemaNode | list[_JsonSchemaNode] | None = schema.get('items')
        if isinstance(items, list):
            # Drafts before 2020-12 spell a tuple as an `items` list; 2020-12 replaced it with `prefixItems`.
            schema['items'] = [self._handle(item) for item in items]
        elif items:
            schema['items'] = self._handle(items)

        if (contains := schema.get('contains')) is not None and self._walks_keyword_subschema(contains):
            schema['contains'] = self._handle(contains)

        return schema

    def _walks_keyword_subschema(self, subschema: _JsonSchemaNode) -> bool:
        """Whether to walk a `propertyNames` or `contains` subschema.

        Inlining drops `$defs`, so a `$ref` left under either would point at nothing. A subschema without one
        is left as written, so `transform()` doesn't rewrite a schema that was already valid.
        """
        return self.prefer_inlined_defs and contains_ref(subschema)

    def _handle_union(self, schema: JsonSchema, union_kind: Literal['allOf', 'anyOf', 'oneOf']) -> JsonSchema:
        try:
            members = schema.pop(union_kind)
        except KeyError:
            return schema

        handled = [self._handle(member) for member in members]

        if self.simplify_nullable_unions:
            handled = self._simplify_nullable_union(handled)
        if len(handled) == 1:
            # Keep a rejecting member wrapped so a sibling `not` cannot overwrite its constraint.
            if isinstance(handled[0], dict) and handled[0].get('not') != {}:
                return handled[0] | schema

        # If we have keys besides the union kind (such as title or discriminator), keep them without modifications
        schema = schema.copy()
        schema[union_kind] = handled
        return schema

    @staticmethod
    def _simplify_nullable_union(cases: list[_JsonSchemaNode]) -> list[_JsonSchemaNode]:
        if len(cases) == 2 and {'type': 'null'} in cases:
            # Find the non-null schema
            non_null_schema = next(
                (item for item in cases if item != {'type': 'null'}),
                None,
            )
            if isinstance(non_null_schema, dict):
                # Create a new schema based on the non-null part, mark as nullable
                new_schema = deepcopy(non_null_schema)
                new_schema['nullable'] = True
                return [new_schema]
            if non_null_schema is not None:
                return cases
            else:  # pragma: no cover
                # they are both null, so just return one of them
                return [cases[0]]

        return cases


class JsonSchemaTransformerWithOutputOverride(JsonSchemaTransformer):
    """A tool-schema transformer that selects a different transformer for output objects."""

    output_object_transformer: ClassVar[type[JsonSchemaTransformer]]


class InlineDefsJsonSchemaTransformer(JsonSchemaTransformer):
    """Transforms the JSON Schema to inline `$defs`, and `$ref`s that point elsewhere in the schema like `#/properties/from`.

    Object keywords (`properties`, `additionalProperties`, `patternProperties`, `propertyNames`) are only walked
    when `type` is `'object'`, and array keywords (`items`, `prefixItems`, `contains`) only when it is `'array'`.
    On a schema with no `type`, or with a `type` list such as `['object', 'null']`, they are left as written,
    so a `$ref` inside them is not inlined and can point at a definition the output no longer contains.
    If the schema is only meant to accept objects (or arrays), set `type` to `'object'` (or `'array'`) to have
    it inlined; for a nullable one, put it in an `anyOf` with `{'type': 'null'}` instead of using a `type` list.

    Keywords that apply to every type, such as `not`, `if`/`then`/`else`, `dependentSchemas` and
    `unevaluatedProperties`, aren't walked, so `transform()` doesn't run under them. When a `$ref` there would be left
    dangling, each one is replaced by its definition as written, and one that leads back into its own definition stays,
    with the definition kept under `$defs`.

    When they all resolve, they stay. If a subclass's `transform()` changes the keywords or direct subschemas of a
    definition one of them points at, or of one it leads to through `$ref`s, that `$ref` points at a second copy of the
    definition as written, named `<name>_as_written`, with any `%` in the name replaced by `_`, and `_2`, `_3` and so
    on added where that is taken. A change to `title`, `$comment`, `examples` or `discriminator` alone
    makes no copy.

    An OpenAPI `discriminator.mapping` is left as written, so its entries can name definitions that are no longer in
    the output. In a schema Pydantic generates, each variant also states its own tag, as a `const` or an `enum`.
    """

    def __init__(self, schema: JsonSchema, *, strict: bool | None = None):
        super().__init__(schema, strict=strict, prefer_inlined_defs=True)

    def _walks_keyword_subschema(self, subschema: _JsonSchemaNode) -> bool:
        # Unlike the base class, walk one without a `$ref` too: `transform()` is the identity here, so the walk
        # only collapses single-member unions.
        return True

    def transform(self, schema: JsonSchema) -> JsonSchema:
        return schema


DEFINITION_KEYS = ('$defs', 'definitions')
"""The keys a schema keeps its definitions under: `$defs`, and draft-07 `definitions`."""


def split_definitions(schema: JsonSchema) -> tuple[JsonSchema, list[object]]:
    """A schema without its definitions, and the definitions under `DEFINITION_KEYS`."""
    root = {key: value for key, value in schema.items() if key not in DEFINITION_KEYS}
    definitions: list[object] = []
    for key in DEFINITION_KEYS:
        group = schema.get(key)
        if isinstance(group, dict):
            definitions.extend(cast(dict[str, object], group).values())
    return root, definitions


def inline_objects(schema: object, depth: int = 1) -> Iterator[tuple[JsonSchema, int]]:
    """Each object with `properties` reached from `schema` through properties, array items and `anyOf`, and its depth.

    The depth is the number of such objects along the path, the object included. `$ref`s aren't followed and
    definitions aren't entered: providers that limit strict schemas were observed to count this way.
    """
    if not isinstance(schema, dict):
        return
    node = cast(JsonSchema, schema)
    properties = node.get('properties')
    children: list[object] = [node.get('items'), *node.get('anyOf', [])]
    child_depth = depth
    if isinstance(properties, dict):
        yield node, depth
        children.extend(cast(dict[str, object], properties).values())
        child_depth = depth + 1
    for child in children:
        yield from inline_objects(child, child_depth)


def require_rubric_scale(numbers: list[int], rubric: str, *, pick_one: str) -> None:
    """Refuse rubric levels, sorted, that are not a scale: two or more whole numbers with none missing in between.

    `Rubric()` and `UseAsRubric` both refuse them where the rubric is written, so the bounds that mark a rubric in
    its schema only ever mark a scale, and a bounded set with a gap or one level is still a pick-one to a decision
    model, as a hand-written tool parameter of that shape always was. `pick_one` is what to use for that instead.
    """
    if len(numbers) < 2:
        raise UserError(f'{rubric} requires at least two levels, as a scale needs a low end and a high end.')
    # Checked from the endpoints, so a wide gap is refused without building the levels in between.
    if numbers[-1] - numbers[0] + 1 != len(numbers):
        raise UserError(
            f'{rubric} levels are numbered without gaps, but got {numbers!r}. '
            f'For options that are not on one scale, use {pick_one}.'
        )
