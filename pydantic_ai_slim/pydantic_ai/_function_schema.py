"""Used to build pydantic validators and JSON schemas from functions.

This module has to use numerous internal Pydantic APIs and is therefore brittle to changes in Pydantic.
"""

from __future__ import annotations as _annotations

import warnings
from collections.abc import Awaitable, Callable, Collection, Mapping, Sequence
from copy import deepcopy
from dataclasses import dataclass, field
from functools import cached_property, partial
from inspect import Parameter, Signature, signature
from typing import TYPE_CHECKING, Any, Concatenate, Literal, Self, cast, get_args, get_origin

from pydantic import ConfigDict, Secret, SecretBytes, SecretStr, TypeAdapter, ValidationError, types as pydantic_types
from pydantic._internal import _decorators, _generate_schema
from pydantic._internal._config import ConfigWrapper
from pydantic.errors import PydanticSchemaGenerationError, PydanticUserError
from pydantic.fields import FieldInfo
from pydantic.json_schema import GenerateJsonSchema
from pydantic.plugin._schema_validator import create_schema_validator
from pydantic_core import SchemaSerializer, SchemaValidator, core_schema, to_json, to_jsonable_python
from typing_extensions import ParamSpec, TypeIs, TypeVar, get_type_hints

from ._griffe import doc_descriptions
from ._run_context import RunContext
from ._utils import (
    await_maybe,
    check_object_json_schema,
    is_async_callable,
    is_list,
    is_model_like,
    is_str_dict,
    is_tuple,
    run_in_executor,
    takes_run_context,
)
from .messages import (
    ToolReturn,
    _keeps_set_file_fields,  # pyright: ignore[reportPrivateUsage]
    _validating_tool_args,  # pyright: ignore[reportPrivateUsage]
)

if TYPE_CHECKING:
    from .tools import DocstringFormat, ObjectJsonSchema


__all__ = ('function_schema',)


@dataclass(kw_only=True)
class FunctionSchema:
    """Internal information about a function schema."""

    function: Callable[..., Any]
    name: str
    description: str | None
    validator: SchemaValidator
    json_schema: ObjectJsonSchema
    takes_ctx: bool
    is_async: bool
    parameter_fields: dict[str, core_schema.TypedDictField] = field(
        default_factory=dict[str, core_schema.TypedDictField]
    )
    """The parameters' fields in the cleaned core schema of `validator`. Empty for a model-like single arg."""
    definitions: list[core_schema.CoreSchema] = field(default_factory=list[core_schema.CoreSchema])
    """The definitions the cleaned core schema keeps for `parameter_fields` to refer to."""
    # if not None, the function takes a single by that name (besides potentially `info`)
    single_arg_name: str | None = None
    single_field_name: str | None = None
    """Name of the single argument if the function takes exactly one value-carrying arg, else `None`.

    Covers both model-like single args (where it equals `single_arg_name`, which uses a wrap validator
    to normalize to `{name: value}`) and primitive single args (where the schema is a
    one-field TypedDict). `None` for multi-arg functions, any function taking `**kwargs`, and a
    single primitive arg the JSON schema leaves out (e.g. one marked `SkipJsonSchema`).

    This is the Python parameter name, which keys the validated args. The JSON schema property is
    named after the parameter's alias instead.

    The "field name" is the wrapper key only — e.g. for `def f(data: dict[str, str])`,
    this is `'data'`. The dict the user sends as `data` keeps all its keys; only the
    outer `{data: ...}` envelope is the wrapper.
    """
    positional_fields: list[str] = field(default_factory=list[str])
    var_positional_field: str | None = None
    return_schema: ObjectJsonSchema = field(default_factory=dict[str, Any])
    """JSON schema for the function's return type. At minimum `{}` (equivalent to `Any`)."""
    revalidator: SchemaValidator | None = None
    """`validator` reading the top-level arguments by Python name only, set when one of them has an alias."""
    json_parameter_serializers: dict[str, SchemaSerializer] = field(default_factory=dict[str, SchemaSerializer])
    """A serializer for each parameter whose schema takes a `Json` value, for `dump_json_parameters`."""
    json_kwargs_serializer: SchemaSerializer | None = None
    """A serializer for the arguments `**kwargs` takes, when its schema takes a `Json` value."""
    secret_parameter_serializers: dict[str, SchemaSerializer] = field(default_factory=dict[str, SchemaSerializer])
    """A serializer for each parameter whose schema takes a secret, for `dump_json_parameters`.

    A secret is a `SecretStr`, `SecretBytes` or `Secret[T]`.
    """
    secret_kwargs_serializer: SchemaSerializer | None = None
    """A serializer for the arguments `**kwargs` takes, when its schema takes a secret."""
    secret_moving_parameters: frozenset[str] = frozenset()
    """The parameters whose schema has a serializer function of its own over a secret, for `dump_json_parameters`.

    Such a function may move a secret in JSON mode only, like by reversing a list.
    """
    secret_moving_kwargs: bool = False
    """Whether the schema of the arguments `**kwargs` takes has a serializer function of its own over a secret."""
    secret_bytes_modes: dict[str, _BytesMode] = field(default_factory=dict[str, '_BytesMode'])
    """The `val_json_bytes` every secret's bytes in a parameter are read with, where `_secret_bytes_mode` finds one."""
    secret_bytes_kwargs_mode: _BytesMode | None = None
    """`secret_bytes_modes` for the arguments `**kwargs` takes."""
    secret_masked_parameters: frozenset[str] = frozenset()
    """Parameters whose secret bytes stay masked, as their union choices read them with different modes.

    No single encoding revalidates under every choice, so the bytes are sent masked, with a warning.
    """
    secret_masked_kwargs: bool = False
    """Whether the arguments `**kwargs` takes stay masked for the reason `secret_masked_parameters` gives."""
    gated_secret_parameters: frozenset[str] = frozenset()
    """The parameters whose dump changed with labelled-union secrets and union secret bytes, held back by the replay gate.

    A parameter is among them where its schema holds a secret in a labelled-union choice, where its secret bytes
    stay masked as union choices disagree, or where a union or definition reference decides their encoding where
    none was found before. With the gate off, only these parameters keep their old dump; every other parameter
    dumps as it does now.
    """
    gated_secret_kwargs: bool = False
    """Whether the arguments `**kwargs` takes are among `gated_secret_parameters`."""
    replay_dumped_parameters: frozenset[str] = frozenset()
    """The gated parameters found a secret serializer for without descending labelled-union tuples.

    A search built before labelled unions were followed found those, so it dumped them with their secrets
    revealed as raw bytes. With the replay gate off, those parameters dump that way again, while the other
    gated parameters, which it never dumped, keep their validated value.
    """
    replay_dumped_kwargs: bool = False
    """Whether the arguments `**kwargs` takes are among `replay_dumped_parameters`."""
    computed_parameter_serializers: dict[str, SchemaSerializer] = field(default_factory=dict[str, SchemaSerializer])
    """A serializer for each parameter whose schema has computed fields, for a `round_trip` `dump_json_parameters`."""
    computed_kwargs_serializer: SchemaSerializer | None = None
    """A serializer for the arguments `**kwargs` takes, when its schema has computed fields."""
    computed_field_names: frozenset[str] = frozenset()
    """The name and any alias of each computed field in the arguments' schemas, for `without_rejected_computed_fields`."""
    warned_of_masked_secret: bool = field(default=False, init=False, repr=False, compare=False)
    """Whether `dump_json_parameters` warned about a secret it sent masked, so it warns once per tool."""

    @property
    def has_gated_secret_dump(self) -> bool:
        """Whether any parameter's dump is held back by the replay gate.

        The shared dispatch asks a replay patch before dumping such a tool's arguments, so a run recorded before
        the patch replays its tool calls with the old arguments. Tools without one never ask.
        """
        return bool(self.gated_secret_parameters or self.gated_secret_kwargs)

    @cached_property
    def parameter_names(self) -> dict[str, str]:
        """Map each JSON schema property named after a parameter's validation alias to that parameter's Python name.

        Each aliased field's JSON schema is generated on its own, on first access, so Pydantic names its property and
        leaves out a field the JSON schema hides, like one marked `SkipJsonSchema`. A property named after a
        parameter's Python name is left out.
        """
        parameter_names: dict[str, str] = {}
        for name, td_field in self.parameter_fields.items():
            if 'validation_alias' not in td_field:
                continue
            field_schema = core_schema.definitions_schema(
                core_schema.typed_dict_schema({name: td_field}), self.definitions
            )
            for alias in GenerateJsonSchema().generate(field_schema).get('properties', {}):
                # A property named after a parameter's Python name names only that parameter, even when it is another
                # one's alias and `validator` gives both the value. Pydantic accepts the clash; remapping or rejecting
                # it would change runs that succeed: https://github.com/pydantic/pydantic-ai/issues/13438
                if alias not in self.parameter_fields:
                    parameter_names[alias] = name
        return parameter_names

    def revalidate(self, args_dict: dict[str, Any], *, context: Any = None) -> dict[str, Any]:
        """Validate arguments that `validator` already produced, after they crossed a boundary as JSON.

        For a single model-like argument they're the `{name: value}` envelope, which `validator` reads as
        unwrapped input when the model also has a field called `name` that accepts a dict. Here the
        envelope's content is validated as the model's input, which is what the first validation produced.

        Otherwise they're keyed by Python name, while `validator` reads a parameter's alias. When that reading
        fails, `revalidator` reads them by name.
        """
        if self.single_arg_name is not None:
            return self.validator.validate_python(_Revalidated(args_dict[self.single_arg_name]), context=context)
        try:
            return self.validator.validate_python(args_dict, context=context)
        except ValidationError:
            # Not the `revalidator` up front: where a parameter's alias is another parameter's name, reading
            # by name would change arguments the alias reading accepts.
            if self.revalidator is None:
                raise
            return self.revalidator.validate_python(args_dict, context=context)

    def without_rejected_computed_fields(
        self, args_dict: dict[str, Any], error: ValidationError
    ) -> dict[str, Any] | None:
        """`args_dict` without the computed fields `revalidate` rejected with `error`, or `None` if it rejected more.

        Arguments dumped without `round_trip` carry each value's computed fields, which a model with
        `extra='forbid'` rejects as extra inputs. Only those inputs are left out: a computed field the schema
        accepts, like a file item's `identifier`, is kept, and so is every argument `error` doesn't point into.
        """
        prefix: tuple[int | str, ...] = () if self.single_arg_name is None else (self.single_arg_name,)
        locs: list[tuple[int | str, ...]] = []
        for detail in error.errors():
            loc = detail['loc']
            if detail['type'] != 'extra_forbidden' or not loc or loc[-1] not in self.computed_field_names:
                return None
            locs.append((*prefix, *loc))
        stripped = deepcopy(args_dict)
        return stripped if all(_removed_at(stripped, loc) for loc in locs) else None

    def dump_json_parameters(
        self, args_dict: dict[str, Any], *, by_alias: bool | None, round_trip: bool, gate_secret_dumps: bool = True
    ) -> dict[str, Any]:
        """Dump each argument whose parameter takes a `Json` value, a secret or computed fields, for `revalidate`.

        Arguments that cross a boundary as JSON go through this first. `round_trip` is the caller's choice of whether
        computed fields are left out, not a copy of how the boundary dumps the arguments afterwards.

        A validated `Json` value is the parsed value, which `validator` rejects, as it reads a JSON string. Only
        `round_trip=True` dumps a `Json` value as a JSON string again, but it also leaves computed fields out, which
        carry fields like `ImageUrl.media_type`. So unless `round_trip` is set, the computed fields are added back from
        the plain dump.

        With `round_trip`, each argument whose parameter has computed fields is dumped too, so they're left out, as
        `validator` may reject them, like a model with `extra='forbid'` does. A `FileUrl`, `BinaryContent` or
        `UploadedFile` keeps the `media_type` and `identifier` its caller set, which `round_trip` would leave out with
        its computed fields. Without `round_trip`, an argument whose parameter only has computed fields is returned as
        it is.

        A `SecretStr`, `SecretBytes` or `Secret[T]` dumps as `'**********'` in JSON mode, which `validator` would take
        as the secret. So the argument is also dumped in Python mode, which keeps the secrets, and each one is
        replaced by its value. A secret whose place in the JSON-mode dump can't be found, like one inside a `Json`
        value, stays masked, and a warning says so, once per tool. Every other argument is returned as it is.
        """
        if not (
            self.json_parameter_serializers
            or self.json_kwargs_serializer
            or self.secret_parameter_serializers
            or self.secret_kwargs_serializer
            or (round_trip and (self.computed_parameter_serializers or self.computed_kwargs_serializer))
        ):
            return args_dict
        masked: list[str] = []
        token = _keeps_set_file_fields.set(round_trip)
        try:
            dumped = {
                name: self._dump_json_argument(
                    name,
                    value,
                    masked,
                    by_alias=by_alias,
                    round_trip=round_trip,
                    gate_secret_dumps=gate_secret_dumps,
                )
                for name, value in args_dict.items()
            }
        finally:
            _keeps_set_file_fields.reset(token)
        if masked and not self.warned_of_masked_secret:
            self.warned_of_masked_secret = True
            warnings.warn(
                f"Tool {self.name!r} will receive `'**********'` in place of the secret at "
                f"{', '.join(f'`{path}`' for path in masked)} in its arguments, as its value can't be sent to the "
                'durable unit. See https://pydantic.dev/docs/ai/capabilities/durable_execution/overview/'
                '#secrets-in-tool-arguments',
                UserWarning,
                stacklevel=2,
            )
        return dumped

    def _dump_json_argument(
        self,
        name: str,
        value: Any,
        masked: list[str],
        *,
        by_alias: bool | None,
        round_trip: bool,
        gate_secret_dumps: bool = True,
    ) -> Any:
        """Dump one argument for `dump_json_parameters`.

        With the replay gate off (`gate_secret_dumps=False`), an argument whose parameter's dump the replay
        gate holds back is returned as it is, as a run recorded before the gate recorded it; every other
        argument dumps as usual.
        """
        if name in self.parameter_fields or name == self.single_arg_name:
            json_serializer = self.json_parameter_serializers.get(name)
            secret_serializer = self.secret_parameter_serializers.get(name)
            computed_serializer = self.computed_parameter_serializers.get(name)
            moves_secrets = name in self.secret_moving_parameters
            bytes_mode = self.secret_bytes_modes.get(name)
            mask_bytes = name in self.secret_masked_parameters
            gated = name in self.gated_secret_parameters
            replay_dumped = name in self.replay_dumped_parameters
        else:
            bytes_mode = self.secret_bytes_kwargs_mode
            json_serializer, secret_serializer = self.json_kwargs_serializer, self.secret_kwargs_serializer
            computed_serializer = self.computed_kwargs_serializer
            moves_secrets = self.secret_moving_kwargs
            mask_bytes = self.secret_masked_kwargs
            gated = self.gated_secret_kwargs
            replay_dumped = self.replay_dumped_kwargs
        if gated and not gate_secret_dumps and not replay_dumped:
            if secret_serializer is not None:
                masked.append(name)
            return value
        serializer = json_serializer or secret_serializer or (computed_serializer if round_trip else None)
        if serializer is None:
            return value
        dump_round_trip = round_trip or json_serializer is not None
        dumped = serializer.to_python(value, mode='json', by_alias=by_alias, round_trip=dump_round_trip, warnings=False)
        if secret_serializer is not None:
            # Not `round_trip`: Pydantic can't dump a secret inside a `Json` value that way. A `Json` value is a
            # JSON string in `dumped`, so the secrets inside one stay masked. Computed fields are left out, so a secret
            # one returns stays masked: the durable unit computes it again.
            kept = serializer.to_python(value, by_alias=by_alias, exclude_computed_fields=True, warnings=False)
            dumped = _with_revealed_secrets(
                dumped,
                kept,
                name,
                masked,
                by_position=not moves_secrets,
                bytes_mode=('utf8' if gated and not gate_secret_dumps else bytes_mode) or 'utf8',
                mask_bytes_secrets=mask_bytes and (not gated or gate_secret_dumps),
            )
        if not round_trip and json_serializer is not None:
            plain = serializer.to_python(value, mode='json', by_alias=by_alias, warnings=False)
            dumped = _with_left_out_fields(dumped, plain)
        return dumped

    async def call(self, args_dict: dict[str, Any], ctx: RunContext[Any]) -> Any:
        args, kwargs = self._call_args(args_dict, ctx)
        if self.is_async:
            function = cast(Callable[[Any], Awaitable[str]], self.function)
            return await function(*args, **kwargs)
        else:
            # A plain `def` may still return an awaitable, which `run_in_executor` would leave un-awaited.
            function = cast(Callable[[Any], str | Awaitable[str]], self.function)
            return await await_maybe(await run_in_executor(function, *args, **kwargs))

    def _call_args(
        self,
        args_dict: dict[str, Any],
        ctx: RunContext[Any],
    ) -> tuple[list[Any], dict[str, Any]]:
        args = [ctx] if self.takes_ctx else []
        if self.positional_fields or self.var_positional_field:
            # Copy before popping so we never mutate the caller's dict. The same validated-args
            # dict is later handed to tool-execute hooks (e.g. `after_tool_execute`), which must
            # still observe the full set of arguments.
            args_dict = dict(args_dict)
        for positional_field in self.positional_fields:
            args.append(args_dict.pop(positional_field))
        if self.var_positional_field:
            args.extend(args_dict.pop(self.var_positional_field))

        return args, args_dict

    def adapt_args_validator(self, args_validator: Callable[..., Any] | None) -> Callable[..., Any] | None:
        """The function a toolset calls as `func(ctx, **args_dict)` to run the tool's `args_validator`.

        A validator is called with keyword arguments whenever it accepts them. Only one that can't bind them, as when it
        mirrors the tool function's positional-only or `*args` parameters, gets them the way the tool function does.
        """
        if args_validator is None or not (self.positional_fields or self.var_positional_field):
            return args_validator
        try:
            # The call binds to the outermost callable, so a `functools.wraps` wrapper isn't looked through.
            sig = signature(args_validator, follow_wrapped=False)
        except (TypeError, ValueError):
            return args_validator

        # `ctx` is positional-only so that a tool parameter named `ctx` stays a keyword argument.
        def call_args_validator(ctx: RunContext[Any], /, **args_dict: Any) -> Any:
            try:
                sig.bind(ctx, **args_dict)
            except TypeError:
                pass
            else:
                return args_validator(ctx, **args_dict)
            # Outside the handler, so the validator's own exceptions don't chain onto the `bind` error.
            args, kwargs = self._call_args(args_dict, ctx)
            if not self.takes_ctx:
                args.insert(0, ctx)
            return args_validator(*args, **kwargs)

        return call_args_validator


def function_schema(
    function: Callable[..., Any],
    schema_generator: type[GenerateJsonSchema],
    *,
    tool_name: str | None = None,
    takes_ctx: bool | None = None,
    docstring_format: DocstringFormat = 'auto',
    require_parameter_descriptions: bool = False,
    attribute_docstrings: bool = True,
    resets_file_url_force_download: bool = True,
) -> FunctionSchema:
    """Build a Pydantic validator and JSON schema from a tool function.

    Args:
        function: The function to build a validator and JSON schema for.
        tool_name: The tool name. Defaults to `function.__name__`.
        takes_ctx: Whether the function takes a `RunContext` first argument.
        docstring_format: The docstring format to use.
        require_parameter_descriptions: Whether to require descriptions for all tool function parameters.
        schema_generator: The JSON schema generator class to use.
        attribute_docstrings: Whether a field's attribute docstring becomes its description in the JSON schema.
        resets_file_url_force_download: Whether the validators reset the `force_download` of each `FileUrl` in the
            arguments to `False`, at any depth, as `sanitize_messages` does. On by default, for a function tool's
            arguments and an output function's, which the model chooses; other callers whose files should keep it pass
            `False`.

    Returns:
        A `FunctionSchema` instance.
    """
    config = ConfigDict(title=function.__name__, use_attribute_docstrings=attribute_docstrings)
    config_wrapper = ConfigWrapper(config)
    gen_schema = _generate_schema.GenerateSchema(config_wrapper)
    errors: list[str] = []

    try:
        sig = signature(function)
    except ValueError as e:
        errors.append(str(e))
        sig = signature(lambda: None)
    original_func = function.func if isinstance(function, partial) else function
    function = cast(Callable[..., Any], function)  # cope with pyright changing the type from the isinstance() check.

    type_hints = get_type_hints(original_func, include_extras=True)

    description, field_descriptions = doc_descriptions(
        original_func, docstring_format=docstring_format, has_return_annotation='return' in type_hints
    )
    schema_context = _FunctionSchemaContext(
        gen_schema=gen_schema,
        type_hints=type_hints,
        field_descriptions=field_descriptions,
        require_parameter_descriptions=require_parameter_descriptions,
        # A `POSITIONAL_OR_KEYWORD` parameter that precedes `*args` must be passed positionally at call
        # time; passing it as a keyword would double-bind with the values unpacked into `*args`. When
        # there's no `*args`, such parameters keep being passed as keywords (the historical behavior).
        has_var_positional=any(p.kind is Parameter.VAR_POSITIONAL for p in sig.parameters.values()),
        errors=errors,
    )

    for index, (name, p) in enumerate(sig.parameters.items()):
        if index == 0 and takes_ctx is None:
            takes_ctx = p.annotation is not sig.empty and is_call_ctx(type_hints[name])
        _add_parameter(schema_context, index, name, p, takes_ctx=takes_ctx)

    if schema_context.missing_param_descriptions:
        errors.append(f'Missing parameter descriptions for {", ".join(schema_context.missing_param_descriptions)}')

    if errors:
        from .exceptions import UserError

        error_details = '\n  '.join(errors)
        raise UserError(f'Error generating schema for {function.__qualname__}:\n  {error_details}')

    core_config = config_wrapper.core_config(None)

    schema, single_field_name, single_arg_name, single_arg_keys = _build_schema(
        schema_context.fields, schema_context.var_kwargs_schema, core_config
    )
    schema = gen_schema.clean_schema(schema)
    parameter_fields, definitions = _cleaned_fields(schema)
    schema_validator = _schema_validator(
        schema,
        function,
        core_config,
        config_wrapper.plugin_settings,
        resets_file_url_force_download=resets_file_url_force_download,
    )
    json_schema = schema_generator().generate(schema)
    revalidator = _by_name_revalidator(
        schema,
        function,
        core_config,
        config_wrapper.plugin_settings,
        resets_file_url_force_download=resets_file_url_force_download,
    )
    arguments = _ArgumentSchemas.of(schema, single_arg_name)
    json_parameter_serializers, json_kwargs_serializer = _argument_serializers(
        arguments, core_config, lambda node: node.get('type') == 'json'
    )
    secret_parameter_serializers, secret_kwargs_serializer = _argument_serializers(
        arguments, core_config, _is_secret_schema
    )
    secret_moving_parameters, secret_moving_kwargs = _secret_moving_arguments(arguments)
    computed_parameter_serializers, computed_kwargs_serializer = _argument_serializers(
        arguments, core_config, lambda node: bool(node.get('computed_fields'))
    )

    if single_arg_keys is not None:
        # For a single model-like arg the tool's JSON schema *is* the model's, so its property names
        # are exactly the top-level keys the model accepts (aliases already resolved by Pydantic).
        # `_validate_single_arg` reads this to tell unwrapped input from a wrapper envelope.
        single_arg_keys.update(json_schema.get('properties', {}))
    elif not json_schema.get('properties'):
        # The model wasn't asked for a field the JSON schema leaves out, so the validated args stay whole.
        single_field_name = None

    # workaround for https://github.com/pydantic/pydantic/issues/10785
    # if we build a custom TypedDict schema (matches when `single_arg_name is None`), we manually set
    # `additionalProperties` in the JSON Schema
    if single_arg_name is not None and not description:
        # if the tool description is not set, and we have a single parameter, take the description from that
        # and set it on the tool
        description = json_schema.pop('description', None)

    name = tool_name or function.__name__
    checked_json_schema = check_object_json_schema(json_schema)

    # Compute return schema eagerly (before Temporal sandbox where TypeAdapter is too slow)
    return_annotation = type_hints.get('return')
    return_schema_type = extract_return_schema_type(return_annotation, function)
    try:
        return_schema: ObjectJsonSchema = TypeAdapter(return_schema_type).json_schema(
            schema_generator=schema_generator, mode='serialization'
        )
    except (PydanticSchemaGenerationError, PydanticUserError):
        warnings.warn(
            f'Could not generate return schema for {original_func.__qualname__!r}: '
            f'unsupported return type {return_annotation!r}. Falling back to unconstrained schema.',
            UserWarning,
            stacklevel=2,
        )
        return_schema = {}

    labelled_union_secret_parameters, labelled_union_secret_kwargs = _labelled_union_secret_parameters(
        arguments, secret_parameter_serializers, secret_kwargs_serializer is not None
    )
    (
        secret_bytes_modes,
        secret_bytes_kwargs_mode,
        secret_masked_parameters,
        secret_masked_kwargs,
    ) = _secret_bytes_modes_and_masked(
        arguments,
        secret_parameter_serializers,
        secret_kwargs_serializer,
        secret_moving_parameters,
        secret_moving_kwargs,
    )
    gated_secret_parameters, gated_secret_kwargs, replay_dumped_parameters, replay_dumped_kwargs = (
        _gated_secret_parameters(
            arguments,
            labelled_union_secret_parameters,
            labelled_union_secret_kwargs,
            secret_bytes_modes,
            secret_bytes_kwargs_mode,
            secret_masked_parameters,
            secret_masked_kwargs,
        )
    )

    return FunctionSchema(
        name=name,
        description=description,
        validator=schema_validator,
        json_schema=checked_json_schema,
        parameter_fields=parameter_fields,
        definitions=definitions,
        single_arg_name=single_arg_name,
        single_field_name=single_field_name,
        positional_fields=schema_context.positional_fields,
        var_positional_field=schema_context.var_positional_field,
        takes_ctx=bool(takes_ctx),
        is_async=is_async_callable(function),
        function=function,
        return_schema=return_schema,
        revalidator=revalidator,
        json_parameter_serializers=json_parameter_serializers,
        json_kwargs_serializer=json_kwargs_serializer,
        secret_parameter_serializers=secret_parameter_serializers,
        secret_kwargs_serializer=secret_kwargs_serializer,
        secret_moving_parameters=secret_moving_parameters,
        secret_moving_kwargs=secret_moving_kwargs,
        secret_bytes_modes=secret_bytes_modes,
        secret_bytes_kwargs_mode=secret_bytes_kwargs_mode,
        secret_masked_parameters=secret_masked_parameters,
        secret_masked_kwargs=secret_masked_kwargs,
        gated_secret_parameters=gated_secret_parameters,
        gated_secret_kwargs=gated_secret_kwargs,
        replay_dumped_parameters=replay_dumped_parameters,
        replay_dumped_kwargs=replay_dumped_kwargs,
        computed_parameter_serializers=computed_parameter_serializers,
        computed_kwargs_serializer=computed_kwargs_serializer,
        computed_field_names=_computed_field_names(arguments),
    )


def _cleaned_fields(
    schema: core_schema.CoreSchema,
) -> tuple[dict[str, core_schema.TypedDictField], list[core_schema.CoreSchema]]:
    """Return the fields of a cleaned parameters schema and the definitions it keeps for them."""
    match schema:
        case {'type': 'definitions', 'schema': {'type': 'typed-dict', 'fields': fields}, 'definitions': definitions}:
            return fields, definitions
        case {'type': 'typed-dict', 'fields': fields}:
            return fields, []
        case _:
            return {}, []


def _schema_validator(
    schema: core_schema.CoreSchema,
    function: Callable[..., Any],
    core_config: core_schema.CoreConfig,
    plugin_settings: dict[str, object] | None,
    *,
    resets_file_url_force_download: bool,
) -> SchemaValidator:
    """A validator for `function`'s arguments `schema`, which installed pydantic plugins observe.

    With `resets_file_url_force_download`, it is a `_ModelChosenValueValidator`.
    """
    # noinspection PyUnresolvedReferences
    validator = create_schema_validator(
        schema,
        function,
        function.__module__,
        function.__qualname__,
        'validate_call',
        core_config,
        plugin_settings,
    )
    # PluggableSchemaValidator is api compatible with SchemaValidator
    schema_validator = cast(SchemaValidator, validator)
    if not resets_file_url_force_download:
        return schema_validator
    return resetting_file_url_force_download(schema_validator)


def resetting_file_url_force_download(validator: SchemaValidator) -> SchemaValidator:
    """`validator`, validating with `_validating_tool_args` set, so a `FileUrl` the model chose is reset."""
    # `_ModelChosenValueValidator` is only compatible with `SchemaValidatorProt`, its `validate_python` and
    # `validate_json`, which are all that tool argument and output validation call.
    return cast(SchemaValidator, _ModelChosenValueValidator(validator))


@dataclass(frozen=True)
class _ModelChosenValueValidator:
    """A validator for what the model chose, such as a tool's arguments, validating with `_validating_tool_args` set.

    So each `FileUrl` in the arguments, which the model chose, has its `force_download` reset. A `ContextVar` set
    around the call rather than a schema of our own: a model or dataclass in the arguments validates with the
    validator its class already built, which no change to the arguments schema reaches, and a wrap validator around
    the arguments would read JSON arguments with Python's rules, which strict fields reject.
    """

    validator: SchemaValidator

    def validate_python(self, input: Any, **kwargs: Any) -> Any:
        token = _validating_tool_args.set(True)
        try:
            return self.validator.validate_python(input, **kwargs)
        finally:
            _validating_tool_args.reset(token)

    def validate_json(self, input: str | bytes | bytearray, **kwargs: Any) -> Any:
        token = _validating_tool_args.set(True)
        try:
            return self.validator.validate_json(input, **kwargs)
        finally:
            _validating_tool_args.reset(token)


def _by_name_revalidator(
    schema: core_schema.CoreSchema,
    function: Callable[..., Any],
    core_config: core_schema.CoreConfig,
    plugin_settings: dict[str, object] | None,
    *,
    resets_file_url_force_download: bool,
) -> SchemaValidator | None:
    """Build `FunctionSchema.revalidator` from the validated arguments' `schema`."""
    by_name_schema = _read_arguments_by_name(schema)
    if by_name_schema is None:
        return None
    return _schema_validator(
        by_name_schema,
        function,
        core_config,
        plugin_settings,
        resets_file_url_force_download=resets_file_url_force_download,
    )


def _read_arguments_by_name(schema: core_schema.CoreSchema) -> core_schema.CoreSchema | None:
    """`schema` reading its top-level arguments by Python name only, or `None` when none of them has an alias.

    Only the arguments' own config changes: nested models, dataclasses and `TypedDict`s keep theirs, which read aliases.
    """
    if schema['type'] == 'definitions':
        by_name_arguments = _read_arguments_by_name(schema['schema'])
        if by_name_arguments is None:
            return None
        by_name_definitions = schema.copy()
        by_name_definitions['schema'] = by_name_arguments
        return by_name_definitions
    if schema['type'] != 'typed-dict' or not any('validation_alias' in f for f in schema['fields'].values()):
        return None
    by_name_arguments = schema.copy()
    by_name_arguments['config'] = {**schema.get('config', {}), 'validate_by_alias': False, 'validate_by_name': True}
    return by_name_arguments


def _with_left_out_fields(round_tripped: Any, plain: Any) -> Any:
    """`round_tripped`, with the fields `round_trip=True` left out of the `plain` dump of the same value added back.

    Those are computed fields: the two dumps differ otherwise only where `round_tripped` holds a `Json` value's JSON
    string, or a serializer that reads `round_trip` wrote something else, and there `round_tripped` is kept.
    """
    if is_str_dict(round_tripped) and is_str_dict(plain):
        merged = {
            key: _with_left_out_fields(round_tripped[key], value) if key in round_tripped else value
            for key, value in plain.items()
        }
        return merged | {key: value for key, value in round_tripped.items() if key not in plain}
    if is_list(round_tripped) and is_list(plain) and len(round_tripped) == len(plain):
        return [_with_left_out_fields(item, plain_item) for item, plain_item in zip(round_tripped, plain)]
    return round_tripped


def _with_revealed_secrets(
    dumped: Any,
    kept: Any,
    path: str,
    masked: list[str],
    *,
    by_position: bool,
    bytes_mode: _BytesMode,
    mask_bytes_secrets: bool = False,
) -> Any:
    """`dumped`, a JSON-mode dump, with each secret that `kept`, the Python-mode dump of the same value, holds revealed.

    A model's fields and a dict's items are paired by their keys' JSON form, as a serializer may reorder a dict. An
    item only `dumped` has, like a computed field, which `kept` leaves out, is kept as dumped. A sequence's items are
    paired by position, only `by_position`: not when a serializer function of the argument's own may have reordered
    them in JSON mode. Where the two dumps differ in shape, as a `Json` value or a serializer that reads the mode makes
    them, `dumped` is kept, and the `path` to it is added to `masked` if `kept` holds a secret.
    """
    if isinstance(kept, Secret | SecretStr | SecretBytes):
        # `isinstance` leaves `Secret`'s type parameter unknown.
        return _revealed_secret(
            dumped,
            cast(Secret[Any] | SecretStr | SecretBytes, kept),
            path,
            masked,
            bytes_mode,
            mask_bytes=mask_bytes_secrets,
        )
    if is_str_dict(dumped) and is_str_dict(kept) and (kept_values := _paired_values(dumped, kept)) is not None:
        return {
            key: _with_revealed_secrets(
                value,
                kept_value,
                f'{path}.{key}',
                masked,
                by_position=by_position,
                bytes_mode=bytes_mode,
                mask_bytes_secrets=mask_bytes_secrets,
            )
            for (key, value), kept_value in zip(dumped.items(), kept_values)
        }
    if (
        by_position
        and is_list(dumped)
        and isinstance(kept, list | tuple)
        # `isinstance` leaves the item type unknown.
        and len(dumped) == len(kept_items := cast(Sequence[Any], kept))
    ):
        return [
            _with_revealed_secrets(
                item,
                kept_item,
                f'{path}[{index}]',
                masked,
                by_position=by_position,
                bytes_mode=bytes_mode,
                mask_bytes_secrets=mask_bytes_secrets,
            )
            for index, (item, kept_item) in enumerate(zip(dumped, kept_items))
        ]
    if _holds_secret(kept):
        masked.append(path)
    return dumped


def _revealed_secret(
    dumped: Any,
    secret: Secret[Any] | SecretStr | SecretBytes,
    path: str,
    masked: list[str],
    bytes_mode: _BytesMode,
    *,
    mask_bytes: bool = False,
) -> Any:
    """`secret`'s value where `dumped` is Pydantic's mask for it, for `_with_revealed_secrets`.

    A serializer that writes the secret its own way, like as a reference to it, keeps that form. A `Json` value holds
    the mask as a JSON string, so it stays masked, and the `path` to it is added to `masked`. Bytes stay masked too
    when `mask_bytes`, as no single encoding revalidates under every union choice.
    """
    mask = to_jsonable_python(secret)
    if dumped == mask:
        value = secret.get_secret_value()
        if mask_bytes and isinstance(value, bytes):
            masked.append(path)
            return dumped
        # UTF-8 bytes stay bytes: that's how the engine's own JSON conversion writes them.
        if isinstance(value, bytes) and bytes_mode != 'utf8':
            return to_jsonable_python(value, bytes_mode=bytes_mode)
        return value
    if dumped == to_json(mask).decode():
        masked.append(path)
    return dumped


def _holds_secret(kept: Any) -> bool:
    """Whether the Python-mode dump `kept` holds a secret anywhere."""
    if isinstance(kept, Secret | SecretStr | SecretBytes):
        return True
    if is_str_dict(kept):
        return any(_holds_secret(value) for value in kept.values())
    # `isinstance` leaves the item type unknown.
    return isinstance(kept, list | tuple | set | frozenset) and any(
        _holds_secret(item) for item in cast(Collection[Any], kept)
    )


def _paired_values(dumped: dict[str, Any], kept: dict[Any, Any]) -> list[Any] | None:
    """`kept`'s values in the order of `dumped`'s items, or `None` when they don't pair.

    Each of `kept`'s items must be in `dumped`. An item only `dumped` has, like a computed field, pairs with `None`,
    which holds no secret.
    """
    # A dict whose keys aren't strings has them in their JSON form in `dumped` only.
    by_json_key: dict[Any, Any] = dict(zip(to_jsonable_python(dict.fromkeys(kept)), kept.values()))
    if len(by_json_key) == len(kept) and by_json_key.keys() <= dumped.keys():
        return [by_json_key.get(key) for key in dumped]
    return None


# Pydantic has no option to dump a secret's value in JSON mode, so the schemas of `SecretStr`, `SecretBytes` and
# `Secret[T]` are told apart by the serializers that mask them. They're private, so they're looked up rather than
# imported: if a Pydantic release renames them, no schema is a secret's, and secrets are sent masked, without a warning.
_SECRET_SERIALIZERS: tuple[Any, ...] = tuple(
    serializer
    for name in ('_serialize_secret', '_serialize_secret_field')
    if (serializer := getattr(pydantic_types, name, None)) is not None
)

_BytesMode = Literal['utf8', 'base64', 'hex']

_PLAIN_SCHEMA_TYPES = frozenset(
    {
        'none',
        'bool',
        'int',
        'float',
        'decimal',
        'str',
        'bytes',
        'date',
        'time',
        'datetime',
        'timedelta',
        'literal',
        'enum',
        'uuid',
        'url',
        'multi-host-url',
        'complex',
    }
)
"""Schema types that read one JSON value with no code of the user's and no choice between schemas."""


@dataclass
class _SecretBytesCollect:
    """The modes collected for one schema, and whether union choices disagreed on them."""

    modes: set[_BytesMode] = field(default_factory=set[_BytesMode])
    union_disagrees: bool = False
    labelled_union_disagrees: bool = False
    bytes_outside_labelled_union: bool = False
    in_labelled_union: bool = False


def _secret_bytes_mode(
    schema: core_schema.CoreSchema, definitions: Mapping[str, Any] | None = None
) -> _BytesMode | None:
    """`base64` or `hex` where every secret's bytes in a value of `schema` are sure to be read with that mode.

    Decided from the schema alone, so a value is never walked. `None`, which sends the bytes as they are, unless
    `schema` is built only of models, dataclasses, `TypedDict`s, lists, tuples, dicts, optionals, defaults, unions,
    definition references, secrets and plain values: no `Any`, validator function, `model_post_init` or extra field,
    each of which could read a secret's bytes another way, or build a secret from text. Union choices are followed
    with any label stripped, and a definition is read as built, not with the config where it is used. Then a secret
    is read only by a `bytes` schema with the `val_json_bytes` of the nearest model, dataclass or `TypedDict` around
    it, as in pydantic-core, and where that is `base64` or `hex` for every one, non-empty UTF-8 text never reads back
    as the bytes it encodes. Choices that read a secret's bytes with different modes decide no mode: see
    `_secret_bytes_masked`.
    """
    collected = _SecretBytesCollect()
    if (
        not _collect_secret_bytes_modes(schema, 'utf8', collected, definitions or {}, set())
        or len(collected.modes) != 1
    ):
        return None
    (mode,) = collected.modes
    return None if mode == 'utf8' else mode


def _secret_bytes_modes_and_masked(
    arguments: _ArgumentSchemas,
    secret_parameter_serializers: dict[str, SchemaSerializer],
    secret_kwargs_serializer: SchemaSerializer | None,
    secret_moving_parameters: frozenset[str],
    secret_moving_kwargs: bool,
) -> tuple[dict[str, _BytesMode], _BytesMode | None, frozenset[str], bool]:
    """Each secret parameter's bytes mode and masked parameters, and the same for `**kwargs`."""
    modes: dict[str, _BytesMode] = {
        name: mode
        for name in secret_parameter_serializers
        if name not in secret_moving_parameters
        and (mode := _secret_bytes_mode(arguments.parameters[name], arguments.definitions_by_ref)) is not None
    }
    kwargs_mode = (
        _secret_bytes_mode(arguments.kwargs, arguments.definitions_by_ref)
        if arguments.kwargs is not None and secret_kwargs_serializer is not None and not secret_moving_kwargs
        else None
    )
    masked = frozenset(
        name
        for name in secret_parameter_serializers
        if name not in secret_moving_parameters
        and _secret_bytes_masked(arguments.parameters[name], arguments.definitions_by_ref)
    )
    masked_kwargs = bool(
        arguments.kwargs is not None
        and secret_kwargs_serializer is not None
        and not secret_moving_kwargs
        and _secret_bytes_masked(arguments.kwargs, arguments.definitions_by_ref)
    )
    return modes, kwargs_mode, masked, masked_kwargs


def _gated_secret_parameters(
    arguments: _ArgumentSchemas,
    labelled_union_secret_parameters: frozenset[str],
    labelled_union_secret_kwargs: bool,
    secret_bytes_modes: dict[str, _BytesMode],
    secret_bytes_kwargs_mode: _BytesMode | None,
    secret_masked_parameters: frozenset[str],
    secret_masked_kwargs: bool,
) -> tuple[frozenset[str], bool, frozenset[str], bool]:
    """The parameters whose dump changed where unions were followed for secret bytes, and for `**kwargs`.

    A union or definition reference decided no secret bytes mode before, so a parameter whose encoding one now
    decides dumps differently, as does one masked where labelled-union choices disagree.
    """
    parameters = (
        labelled_union_secret_parameters
        | secret_masked_parameters
        | frozenset(
            name
            for name in secret_bytes_modes
            if _contains_schema(
                arguments.parameters[name], _is_union_or_definition_ref, arguments.definitions_by_ref, set()
            )
        )
    )
    kwargs = bool(
        labelled_union_secret_kwargs
        or secret_masked_kwargs
        or (
            secret_bytes_kwargs_mode is not None
            and arguments.kwargs is not None
            and _contains_schema(arguments.kwargs, _is_union_or_definition_ref, arguments.definitions_by_ref, set())
        )
    )
    replay_dumped = frozenset(
        name
        for name in parameters
        if _contains_schema(
            arguments.parameters[name],
            _is_secret_schema,
            arguments.definitions_by_ref,
            set(),
            descend_tuples=False,
        )
    )
    replay_dumped_kwargs = bool(
        kwargs
        and arguments.kwargs is not None
        and _contains_schema(
            arguments.kwargs, _is_secret_schema, arguments.definitions_by_ref, set(), descend_tuples=False
        )
    )
    return parameters, kwargs, replay_dumped, replay_dumped_kwargs


def _is_union_or_definition_ref(node: Mapping[str, Any]) -> bool:
    """Whether `node` is a union or a definition reference, either of which decides no secret bytes mode before unions were followed."""
    return node.get('type') in ('union', 'definition-ref')


def _is_labelled_union(node: Mapping[str, Any]) -> bool:
    """Whether `node` is a union whose choices carry `Tag` labels."""
    choices: Sequence[Any] = node.get('choices') or []
    return node.get('type') == 'union' and any(is_tuple(choice) for choice in choices)


def _labelled_union_secret_parameters(
    arguments: _ArgumentSchemas,
    secret_parameter_serializers: Collection[str],
    has_secret_kwargs_serializer: bool,
) -> tuple[frozenset[str], bool]:
    """The secret parameters whose schemas hold a secret inside a labelled-union choice, and for `**kwargs`.

    A labelled union holding no secret does not count: its presence alone changed no dump.
    """

    def is_labelled_union_with_secret(node: Mapping[str, Any]) -> bool:
        return _is_labelled_union(node) and _contains_schema(
            node, _is_secret_schema, arguments.definitions_by_ref, set()
        )

    parameters = frozenset(
        name
        for name in secret_parameter_serializers
        if _contains_schema(
            arguments.parameters[name], is_labelled_union_with_secret, arguments.definitions_by_ref, set()
        )
    )
    kwargs = (
        arguments.kwargs is not None
        and has_secret_kwargs_serializer
        and _contains_schema(arguments.kwargs, is_labelled_union_with_secret, arguments.definitions_by_ref, set())
    )
    return parameters, kwargs


def _secret_bytes_masked(schema: core_schema.CoreSchema, definitions: dict[str, Any]) -> bool:
    """Whether secret bytes in a labelled union in `schema` stay masked, as its choices read them with different modes.

    No single encoding revalidates under every choice, so sending the bytes encoded any one way would corrupt
    them under another. A plain union's choices disagreeing keeps its bytes as they are, as before: masking them
    would take a secret such calls send today, where the validated choice reads them as sent. Bytes outside every
    labelled union likewise keep going as they are. Where the schema isn't followed at all, the bytes likewise
    keep going as they are.
    """
    collected = _SecretBytesCollect()
    return (
        _collect_secret_bytes_modes(schema, 'utf8', collected, definitions, set())
        and collected.labelled_union_disagrees
        and not collected.bytes_outside_labelled_union
    )


def _stock_secret_leaves(schema: Mapping[str, Any]) -> set[str] | None:
    """The types of the plain schemas that the secret `schema` reads its value with, or `None` if it isn't stock.

    Stock is what Pydantic builds for `SecretBytes`, `SecretStr` and `Secret[T]` of a plain `T`, not a subclass's own
    schema or a validator on `T`: such a schema may read its value some other way than as the plain type does, and
    build bytes from text.
    """
    leaves: set[str] = set()
    match schema:
        case {'type': 'is-instance'}:
            return leaves
        case {'type': str(plain_type)} if plain_type in _PLAIN_SCHEMA_TYPES:
            return {plain_type}
        case {'type': 'json-or-python', 'json_schema': json_schema, 'python_schema': python_schema}:
            children = [json_schema, python_schema]
        case {'type': 'union', 'choices': choices}:
            # A labelled union's choices are `(schema, label)` tuples.
            children = [choice[0] if is_tuple(choice) else choice for choice in choices]
        case {'type': 'function-after' | 'function-wrap', 'function': {'function': function}, 'schema': inner} if (
            _is_secret_function(function)
        ):
            children = [inner]
        case _:
            return None
    for child in children:
        child_leaves = _stock_secret_leaves(child)
        if child_leaves is None:
            return None
        leaves |= child_leaves
    return leaves


def _is_secret_function(function: Any) -> bool:
    """Whether `function` is one that Pydantic's schema for `SecretBytes`, `SecretStr` or `Secret[T]` validates with.

    `Secret[T]`'s is private, so it is matched by name: if a Pydantic release renames it, no `Secret[T]` is stock, and
    their parameters keep `main`'s raw bytes.
    """
    if isinstance(function, type):
        return issubclass(function, SecretBytes | SecretStr | Secret)
    return getattr(function, '__qualname__', '').startswith('Secret.__get_pydantic_core_schema__')


def _add_secret_bytes_mode(schema: Mapping[str, Any], mode: _BytesMode, collected: _SecretBytesCollect) -> bool:
    """Add `mode` if the secret `schema` reads bytes. `False` if it isn't a stock secret of one type.

    A secret that also reads text, like `Secret[str | bytes]`, may take a JSON string as text, not as bytes.
    """
    leaves = _stock_secret_leaves(schema)
    if leaves is None or ('bytes' in leaves and len(leaves) > 1):
        return False
    if 'bytes' in leaves:
        collected.modes.add(mode)
        if not collected.in_labelled_union:
            collected.bytes_outside_labelled_union = True
    return True


def _collect_secret_bytes_modes(
    schema: Mapping[str, Any],
    mode: _BytesMode,
    collected: _SecretBytesCollect,
    definitions: Mapping[str, Any],
    seen: set[str],
) -> bool:
    """Add to `collected.modes` the mode of each secret over bytes in `schema`, read with `mode` unless a config says otherwise.

    `False` where `schema` isn't built only as `_secret_bytes_mode` requires. `union_disagrees` is marked where two
    union choices contribute different single modes, which no one encoding revalidates under.
    """
    if _is_secret_schema(schema):
        return _add_secret_bytes_mode(schema, mode, collected)
    if schema.get('type') in _PLAIN_SCHEMA_TYPES:
        return True
    if (choice := _collect_choice_secret_bytes_modes(schema, mode, collected, definitions, seen)) is not None:
        return choice
    if schema.get('extra_behavior') == 'allow' or schema.get('post_init') or schema.get('custom_init'):
        return False
    if schema.get('type') in ('model', 'dataclass', 'typed-dict'):
        config: dict[str, Any] = schema.get('config') or {}
        if config.get('extra_fields_behavior') == 'allow':
            return False
        mode = config.get('val_json_bytes', 'utf8')
    children = _bytes_mode_children(schema)
    return children is not None and all(
        _collect_secret_bytes_modes(child, mode, collected, definitions, seen) for child in children
    )


def _collect_definition_secret_bytes_modes(
    schema: Mapping[str, Any],
    collected: _SecretBytesCollect,
    definitions: Mapping[str, Any],
    seen: set[str],
) -> bool:
    """Collect modes under a definition reference, read as built and followed once per walk."""
    ref = schema['schema_ref']
    if ref in seen:
        return True
    definition = definitions.get(ref)
    if definition is None:
        return False
    seen.add(ref)
    return _collect_secret_bytes_modes(definition, 'utf8', collected, definitions, seen)


def _collect_choice_secret_bytes_modes(
    schema: Mapping[str, Any],
    mode: _BytesMode,
    collected: _SecretBytesCollect,
    definitions: Mapping[str, Any],
    seen: set[str],
) -> bool | None:
    """Collect modes under a definition reference or a union, or `None` where `schema` is neither.

    A definition reads as built, not with the config where it is used, and is followed once per walk: a repeat
    of it contributes no new mode. A labelled union's choices are `(schema, label)` tuples. `union_disagrees` is
    marked where two choices contribute different single modes, or a choice below disagreed.
    """
    if schema.get('type') == 'definition-ref':
        return _collect_definition_secret_bytes_modes(schema, collected, definitions, seen)
    if schema.get('type') == 'union':
        return _collect_union_secret_bytes_modes(schema, mode, collected, definitions, seen)
    return None


def _collect_union_secret_bytes_modes(
    schema: Mapping[str, Any],
    mode: _BytesMode,
    collected: _SecretBytesCollect,
    definitions: Mapping[str, Any],
    seen: set[str],
) -> bool:
    """Collect modes under a union's choices, marking disagreement where single-mode choices differ."""
    labelled = any(is_tuple(choice) for choice in schema['choices'])
    was_in_labelled_union = collected.in_labelled_union
    if labelled:
        collected.in_labelled_union = True
    choice_modes: list[set[_BytesMode]] = []
    for choice in schema['choices']:
        child = _SecretBytesCollect(in_labelled_union=collected.in_labelled_union)
        if not _collect_secret_bytes_modes(choice[0] if is_tuple(choice) else choice, mode, child, definitions, seen):
            return False
        collected.modes |= child.modes
        collected.union_disagrees = collected.union_disagrees or child.union_disagrees
        collected.labelled_union_disagrees = collected.labelled_union_disagrees or child.labelled_union_disagrees
        collected.bytes_outside_labelled_union = (
            collected.bytes_outside_labelled_union or child.bytes_outside_labelled_union
        )
        choice_modes.append(child.modes)
    collected.in_labelled_union = was_in_labelled_union
    if len({next(iter(child_modes)) for child_modes in choice_modes if len(child_modes) == 1}) > 1:
        collected.union_disagrees = True
        if labelled:
            collected.labelled_union_disagrees = True
    return True


def _bytes_mode_children(schema: Mapping[str, Any]) -> list[Mapping[str, Any]] | None:
    """The schemas under `schema` that `_secret_bytes_mode` follows, or `None` where it doesn't follow `schema`."""
    match schema:
        case {'type': 'model' | 'dataclass' | 'nullable' | 'default', 'schema': inner}:
            return [inner]
        case {'type': 'model-fields' | 'typed-dict', 'fields': fields} if 'extras_schema' not in schema:
            return [field_schema['schema'] for field_schema in fields.values()]
        case {'type': 'dataclass-args', 'fields': fields}:
            return [field_schema['schema'] for field_schema in fields]
        case {'type': 'lax-or-strict', 'lax_schema': lax, 'strict_schema': strict}:
            # Pydantic's own choice between two schemas of one type, by strictness.
            return [lax, strict]
        case {'type': 'list', 'items_schema': items}:
            return [items]
        case {'type': 'tuple', 'items_schema': items}:
            return list(items)
        case {'type': 'dict', 'keys_schema': keys, 'values_schema': values}:
            return [keys, values]
        case _:
            return None


_NON_SCHEMA_KEYS = frozenset({'metadata', 'serialization', 'default'})
"""Core schema keys whose values aren't validation schemas, so a `{'type': 'json'}` dict there isn't a `Json` value."""


def _is_secret_schema(schema: Mapping[str, Any]) -> bool:
    """Whether `schema` is that of a `SecretStr`, `SecretBytes` or `Secret[T]`, or a subclass, which JSON mode masks."""
    serialization = schema.get('serialization')
    return is_str_dict(serialization) and serialization.get('function') in _SECRET_SERIALIZERS


@dataclass(frozen=True)
class _ArgumentSchemas:
    """A function's arguments core schema, split into each parameter's schema, `**kwargs`' and their definitions."""

    parameters: dict[str, core_schema.CoreSchema]
    kwargs: core_schema.CoreSchema | None
    definitions: list[core_schema.CoreSchema]
    definitions_by_ref: dict[str, Any]

    @classmethod
    def of(cls, schema: core_schema.CoreSchema, single_arg_name: str | None) -> _ArgumentSchemas:
        definitions: list[core_schema.CoreSchema] = []
        arguments_schema = schema
        if schema['type'] == 'definitions':
            definitions = schema['definitions']
            arguments_schema = schema['schema']
        parameters, kwargs = _argument_schemas(arguments_schema, single_arg_name)
        definitions_by_ref = {definition['ref']: definition for definition in definitions if 'ref' in definition}
        return cls(parameters, kwargs, definitions, definitions_by_ref)

    def contains(self, schema: Any, matches: Callable[[dict[str, Any]], bool]) -> bool:
        return _contains_schema(schema, matches, self.definitions_by_ref, set())


def _argument_serializers(
    arguments: _ArgumentSchemas,
    core_config: core_schema.CoreConfig,
    matches: Callable[[dict[str, Any]], bool],
) -> tuple[dict[str, SchemaSerializer], SchemaSerializer | None]:
    """A serializer for each parameter, and for `**kwargs`, whose schema contains one that `matches`."""
    parameter_serializers = {
        name: _serializer(parameter_schema, arguments.definitions, core_config)
        for name, parameter_schema in arguments.parameters.items()
        if arguments.contains(parameter_schema, matches)
    }
    kwargs_serializer = (
        _serializer(arguments.kwargs, arguments.definitions, core_config)
        if arguments.kwargs is not None and arguments.contains(arguments.kwargs, matches)
        else None
    )
    return parameter_serializers, kwargs_serializer


def _removed_at(value: Any, loc: tuple[int | str, ...]) -> bool:
    """Remove the key at `loc` from `value`, returning whether `loc` was a path to a key in it.

    A location through a union member's tag, for example, isn't one.
    """
    *path, name = loc
    for key in path:
        if is_str_dict(value) and isinstance(key, str) and key in value:
            value = value[key]
        elif is_list(value) and isinstance(key, int) and 0 <= key < len(value):
            value = value[key]
        else:
            return False
    if not (is_str_dict(value) and name in value):
        return False
    del value[name]
    return True


def _computed_field_names(arguments: _ArgumentSchemas) -> frozenset[str]:
    """The name and any alias of each computed field in the schema of a parameter or of `**kwargs`.

    A name that is also an ordinary field's name or alias anywhere in those schemas is left out, as an extra input
    with that name may be that field's, dumped under a name its model doesn't accept, rather than a computed field.
    """
    names: set[str] = set()
    field_names: set[str] = set()

    def collect(node: dict[str, Any]) -> bool:
        names.update(_own_computed_field_names(node))
        field_names.update(_own_field_names(node))
        # Never a match, so every schema is visited.
        return False

    for schema in (*arguments.parameters.values(), arguments.kwargs):
        arguments.contains(schema, collect)
    return frozenset(names - field_names)


def _own_computed_field_names(node: dict[str, Any]) -> set[str]:
    """The name and any alias of each computed field of a model or dataclass schema."""
    names: set[str] = set()
    # Only a model or dataclass schema's list of them: a `fields` mapping can have a field named `computed_fields`.
    if not isinstance(computed_fields := node.get('computed_fields'), list):
        return names
    for computed in cast(list[dict[str, Any]], computed_fields):
        names.add(computed['property_name'])
        if (alias := computed.get('alias')) is not None:
            names.add(alias)
    return names


def _own_field_names(node: dict[str, Any]) -> set[str]:
    """The name and each alias of each field of a model's, typed dict's or dataclass's fields schema."""
    names: set[str] = set()
    if node.get('type') not in ('model-fields', 'typed-dict', 'dataclass-args'):
        return names
    fields: list[dict[str, Any]] | dict[str, dict[str, Any]] = node['fields']
    # A dataclass's arguments are a list of fields with a `name`, the others a mapping by name.
    named_fields = [(arg['name'], arg) for arg in fields] if isinstance(fields, list) else fields.items()
    for name, field_schema in named_fields:
        names.add(name)
        names.update(_alias_names(field_schema.get('validation_alias')))
        names.update(_alias_names(field_schema.get('serialization_alias')))
    return names


def _alias_names(alias: Any) -> set[str]:
    """Each string in a field's alias: a name, an alias path's keys or the keys of each of its alias choices."""
    if isinstance(alias, str):
        return {alias}
    names: set[str] = set()
    if isinstance(alias, list):
        for item in cast(list[Any], alias):
            names |= _alias_names(item)
    return names


def _secret_moving_arguments(arguments: _ArgumentSchemas) -> tuple[frozenset[str], bool]:
    """The parameters, and whether `**kwargs`, whose schema has a serializer function of its own over a secret.

    That is a field, model or annotated serializer over a node that takes a secret or any value, which may hold one.
    """

    def moves_secrets(node: dict[str, Any]) -> bool:
        serialization = node.get('serialization')
        if not is_str_dict(serialization) or _is_secret_schema(node):
            return False
        return serialization.get('type') in ('function-plain', 'function-wrap') and arguments.contains(
            node, lambda n: _is_secret_schema(n) or n.get('type') == 'any'
        )

    parameters = frozenset(
        name
        for name, parameter_schema in arguments.parameters.items()
        if arguments.contains(parameter_schema, moves_secrets)
    )
    return parameters, arguments.contains(arguments.kwargs, moves_secrets)


def _argument_schemas(
    schema: core_schema.CoreSchema, single_arg_name: str | None
) -> tuple[dict[str, core_schema.CoreSchema], core_schema.CoreSchema | None]:
    """The schema of each parameter, and of any `**kwargs`, in the arguments `schema` outside its definitions."""
    if single_arg_name is not None:
        assert schema['type'] == 'function-wrap'
        return {single_arg_name: schema['schema']}, None
    assert schema['type'] == 'typed-dict'
    return {name: td_field['schema'] for name, td_field in schema['fields'].items()}, schema.get('extras_schema')


def _serializer(
    schema: core_schema.CoreSchema, definitions: list[core_schema.CoreSchema], core_config: core_schema.CoreConfig
) -> SchemaSerializer:
    return SchemaSerializer(core_schema.definitions_schema(schema, definitions) if definitions else schema, core_config)


def _contains_schema(
    schema: Any,
    matches: Callable[[dict[str, Any]], bool],
    definitions: dict[str, Any],
    seen: set[str],
    descend_tuples: bool = True,
) -> bool:
    """Whether `schema` validates a value with a schema that `matches` anywhere, including in the `definitions`.

    A labelled union's `choices` are `(schema, label)` tuples, so a tuple is descended like a list, unless
    `descend_tuples` is off, as a search built before labelled unions were followed runs.
    """
    if is_list(schema) or (descend_tuples and is_tuple(schema)):
        return any(_contains_schema(item, matches, definitions, seen, descend_tuples=descend_tuples) for item in schema)
    if not is_str_dict(schema):
        return False
    if matches(schema):
        return True
    if schema.get('type') == 'definition-ref' and (ref := schema['schema_ref']) not in seen:
        seen.add(ref)
        return _contains_schema(definitions.get(ref), matches, definitions, seen, descend_tuples=descend_tuples)
    return any(
        _contains_schema(value, matches, definitions, seen, descend_tuples=descend_tuples)
        for key, value in schema.items()
        if key not in _NON_SCHEMA_KEYS
    )


@dataclass(kw_only=True)
class _FunctionSchemaContext:
    """The validator fields `function_schema` builds from a tool function's parameters, one parameter at a time."""

    gen_schema: _generate_schema.GenerateSchema
    type_hints: dict[str, Any]
    field_descriptions: dict[str, str]
    require_parameter_descriptions: bool
    has_var_positional: bool
    errors: list[str]
    """Where each parameter that can't be a tool argument is reported, shared with `function_schema`."""
    fields: dict[str, core_schema.TypedDictField] = field(default_factory=dict[str, core_schema.TypedDictField])
    positional_fields: list[str] = field(default_factory=list[str])
    var_positional_field: str | None = None
    var_kwargs_schema: core_schema.CoreSchema | None = None
    missing_param_descriptions: set[str] = field(default_factory=set[str])
    decorators: _decorators.DecoratorInfos = field(default_factory=_decorators.DecoratorInfos)


def _add_parameter(
    schema_context: _FunctionSchemaContext, index: int, name: str, p: Parameter, *, takes_ctx: bool | None
) -> None:
    """Add the parameter `p` at `index`, unless it is the `RunContext` argument or misuses `RunContext`."""
    if p.annotation is Parameter.empty:
        if takes_ctx and index == 0:
            # should be the `context` argument, skip
            return
        # TODO warn?
        annotation = Any
    else:
        annotation = schema_context.type_hints[name]

        if index == 0 and takes_ctx:
            if not is_call_ctx(annotation):
                schema_context.errors.append(
                    'First parameter of tools that take context must be annotated with RunContext[...]'
                )
            return
        elif not takes_ctx and is_call_ctx(annotation):
            schema_context.errors.append('RunContext annotations can only be used with tools that take context')
            return
        elif index != 0 and is_call_ctx(annotation):
            schema_context.errors.append('RunContext annotations can only be used as the first argument')
            return

    _add_field(schema_context, p, annotation)


def _add_field(schema_context: _FunctionSchemaContext, p: Parameter, annotation: Any) -> None:
    field_name = p.name

    if schema_context.require_parameter_descriptions and field_name not in schema_context.field_descriptions:
        schema_context.missing_param_descriptions.add(field_name)

    if p.kind == Parameter.VAR_KEYWORD:
        schema_context.var_kwargs_schema = schema_context.gen_schema.generate_schema(annotation)
        return

    if p.kind == Parameter.VAR_POSITIONAL:
        annotation = list[annotation]

    required = p.default is Parameter.empty
    # FieldInfo.from_annotated_attribute expects a type, `annotation` is Any
    annotation = cast(type[Any], annotation)
    if required:
        field_info = FieldInfo.from_annotation(annotation)
    else:
        field_info = FieldInfo.from_annotated_attribute(annotation, p.default)
    if field_info.description is None:
        field_info.description = schema_context.field_descriptions.get(field_name)

    td_schema = schema_context.gen_schema._generate_td_field_schema(  # pyright: ignore[reportPrivateUsage]
        field_name,
        field_info,
        schema_context.decorators,
        required=required,
    )
    schema_context.fields[field_name] = td_schema
    # noinspection PyTypeChecker
    metadata = td_schema.setdefault('metadata', {})
    metadata['is_model_like'] = is_model_like(annotation)

    if p.kind == Parameter.POSITIONAL_ONLY or (
        schema_context.has_var_positional and p.kind == Parameter.POSITIONAL_OR_KEYWORD
    ):
        schema_context.positional_fields.append(field_name)
    elif p.kind == Parameter.VAR_POSITIONAL:
        schema_context.var_positional_field = field_name


P = ParamSpec('P')
R = TypeVar('R')


WithCtx = Callable[Concatenate[RunContext[Any], P], R]
WithoutCtx = Callable[P, R]
TargetCallable = WithCtx[P, R] | WithoutCtx[P, R]


def takes_ctx(callable_obj: TargetCallable[P, R]) -> TypeIs[WithCtx[P, R]]:
    """Check if a callable takes a `RunContext` first argument.

    Args:
        callable_obj: The callable to check.

    Returns:
        `True` if the callable takes a `RunContext` as first argument, `False` otherwise.
    """
    return takes_run_context(callable_obj)


def _build_schema(
    fields: dict[str, core_schema.TypedDictField],
    var_kwargs_schema: core_schema.CoreSchema | None,
    core_config: core_schema.CoreConfig,
) -> tuple[core_schema.CoreSchema, str | None, str | None, set[str] | None]:
    """Generate a typed dict schema for function parameters.

    Args:
        fields: The fields to generate a typed dict schema for.
        var_kwargs_schema: The variable keyword arguments schema.
        core_config: The core configuration.

    Returns:
        tuple of (generated core schema, single field name, single arg name, single arg model keys).
        The single field name is set when there is exactly one field and no `**kwargs`, and the single
        arg name only when that field is also model-like. `function_schema` drops the single field name
        when the generated JSON schema leaves a primitive field out. The keys set is empty here and filled
        in by `function_schema` from the generated JSON schema.
    """
    single_field_name: str | None = None
    if len(fields) == 1 and var_kwargs_schema is None:
        name = single_field_name = next(iter(fields))
        td_field = fields[name]
        metadata = td_field.get('metadata') or {}
        if metadata.get('is_model_like'):
            # The JSON schema sent to the model is the model-like parameter's schema directly (unwrapped),
            # so the model generates its fields at the top level rather than inside a redundant wrapper.
            # The validator output is wrapped to `{name: value}` so validated args are always a dict
            # keyed by parameter name — matching the contract that hooks and `call_tool` rely on.
            # Use a wrap validator so we also accept the already-wrapped `{name: value}` shape, which
            # a caller re-validating previously validated args after a serialization round-trip passes
            # unless it goes through `FunctionSchema.revalidate`.
            # `accepted_keys` lets the validator tell that wrapper shape apart from genuine unwrapped
            # input for a model with a field (or alias) named `name`; `function_schema` fills it from
            # the generated JSON schema so we don't rebuild the model's schema just to read its keys.
            accepted_keys: set[str] = set()
            return (
                core_schema.no_info_wrap_validator_function(
                    partial(_validate_single_arg, name=name, accepted_keys=accepted_keys),
                    td_field['schema'],
                ),
                name,
                name,
                accepted_keys,
            )

    extra_behavior: Literal['allow', 'forbid'] = 'allow' if var_kwargs_schema else 'forbid'
    td_schema = core_schema.typed_dict_schema(
        fields,
        config=core_config,
        extra_behavior=extra_behavior,
        extras_schema=var_kwargs_schema,
    )
    return td_schema, single_field_name, None, None


@dataclass
class _Revalidated:
    """A single model-like argument's already-validated value, passed in by `FunctionSchema.revalidate`."""

    value: Any


def _is_wrapped_single_arg(value: Any, name: str) -> TypeIs[dict[Any, Any]]:
    return isinstance(value, dict) and list(cast(dict[Any, Any], value)) == [name]


def _validate_single_arg(
    value: Any,
    handler: core_schema.ValidatorFunctionWrapHandler,
    *,
    name: str,
    accepted_keys: set[str],
) -> dict[str, Any]:
    if isinstance(value, _Revalidated):
        return {name: handler(value.value)}
    if not _is_wrapped_single_arg(value, name):
        # Plain unwrapped model input, as emitted against the flattened JSON schema.
        return {name: handler(value)}
    if name not in accepted_keys:
        # `name` isn't a key the model accepts, so `{name: ...}` can only be a wrapper envelope (e.g.
        # re-validated args after a serialization round-trip). Unwrap it; a bad payload still raises here.
        return {name: handler(value[name])}
    # `name` is a real field or alias, so `{name: ...}` is normally genuine unwrapped input. Validate it
    # as-is, falling back to unwrapping the envelope only when that fails (the round-trip of such a model).
    # If the field accepts both shapes (e.g. it's typed `Any`) the two are indistinguishable; we prefer
    # the unwrapped reading, so re-validating such a model's envelope here isn't idempotent. Callers that
    # know they hold an envelope use `FunctionSchema.revalidate`, which doesn't guess.
    try:
        return {name: handler(value)}
    except ValidationError:
        return {name: handler(value[name])}


def extract_return_schema_type(return_annotation: Any, function: Callable[..., Any]) -> Any:
    """Extract the type to generate a return schema for.

    Always returns a type — every function has a return schema:
    - No annotation (`None` from `get()`) → `Any` (produces `{}`)
    - `-> None` (`type(None)`) → `type(None)` (produces `{"type": "null"}`)
    - `-> Any` → `Any` (produces `{}`)
    - `-> Self` → resolved to owning class for bound methods
    - Bare `ToolReturn` → `Any` (pre-generic legacy form)
    - `ToolReturn[Any]` → `Any` (produces `{}`)
    - `ToolReturn[T]` → `T`
    - Other types → the type itself
    """
    if return_annotation is None:
        # No annotation — untyped, same as Any
        return Any
    if return_annotation is type(None):
        return type(None)
    # Bare ToolReturn without type parameter — pre-generic legacy form
    if return_annotation is ToolReturn:
        return Any
    # Resolve Self to the owning class for bound methods.
    # Only works when the function is already bound (e.g. instance.method);
    # unbound methods and classmethods fall back to Any since there's no
    # instance to infer the class from.
    if return_annotation is Self:
        self_obj = getattr(function, '__self__', None)
        if self_obj is not None:
            return cast(type[Any], type(self_obj))
        return Any
    if get_origin(return_annotation) is ToolReturn:
        type_args = get_args(return_annotation)
        inner_type = type_args[0] if type_args else Any
        return inner_type
    return return_annotation


def is_call_ctx(annotation: Any) -> bool:
    """Return whether the annotation is the `RunContext` class, parameterized or not."""
    return annotation is RunContext or get_origin(annotation) is RunContext


def find_typed_parameter(
    function: Callable[..., Any],
    type_hints: dict[str, Any],
    predicate: Callable[[Any], bool],
    type_name: str,
    callable_kind: str = 'Callable',
) -> str | None:
    """Find the sole parameter matching an annotation predicate, rejecting ambiguous signatures."""
    parameters = [name for name, annotation in type_hints.items() if name != 'return' and predicate(annotation)]
    if len(parameters) > 1:
        from .exceptions import UserError

        raise UserError(f'{callable_kind} {function.__qualname__!r} cannot take more than one `{type_name}` parameter.')
    return parameters[0] if parameters else None


def validate_schema_signature(
    function: Callable[..., Any],
    sig: Signature,
    type_hints: dict[str, Any],
    ctx_parameter: str | None,
) -> None:
    """Validate annotations needed to build a schema around an optional `RunContext` parameter."""
    if ctx_parameter is not None and sig.parameters[ctx_parameter].kind is Parameter.VAR_POSITIONAL:
        from .exceptions import UserError

        raise UserError('RunContext cannot be used as a variadic positional parameter (`*args`)')
    for parameter in sig.parameters.values():
        if parameter.name != ctx_parameter and parameter.name not in type_hints:
            from .exceptions import UserError

            raise UserError(
                f'Error generating schema for {function.__qualname__}:\n'
                f'  Parameter {parameter.name!r} must have a type annotation'
            )
