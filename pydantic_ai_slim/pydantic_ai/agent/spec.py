"""Agent specification for constructing agents from YAML/JSON/dict specs."""

from __future__ import annotations

import functools
import importlib
import importlib.metadata
import importlib.util
import inspect
import os
import pkgutil
import re
import warnings
from collections.abc import Callable, Collection, Iterator, Mapping, Sequence
from contextvars import ContextVar
from copy import deepcopy
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal, NotRequired, TypeAlias, Union, cast, get_args, get_origin

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    PydanticUserError,
    SecretStr,
    TypeAdapter,
    ValidationError,
    create_model,
    model_serializer,
    with_config,
)
from pydantic_core import from_json, to_json
from pydantic_core.core_schema import SerializationInfo, SerializerFunctionWrapHandler
from typing_extensions import TypedDict

from pydantic_ai._agent_graph import EndStrategy
from pydantic_ai._spec import (
    CapabilitySpec,
    ProviderSpec,
    build_registry,
    build_schema_types,
    has_generated_dataclass_init,
)
from pydantic_ai._utils import get_function_type_hints, is_str_dict
from pydantic_ai.agent._spec_provider_types import SpecProvider
from pydantic_ai.agent._spec_providers import SPEC_PROVIDER_DEFS, SPEC_PROVIDERS
from pydantic_ai.agent.abstract import AgentRetries
from pydantic_ai.exceptions import UserError
from pydantic_ai.providers import Provider
from pydantic_ai.settings import ModelSettings
from pydantic_ai.template import TemplateStr

if TYPE_CHECKING:
    from pydantic_ai.capabilities.abstract import AbstractCapability
    from pydantic_ai.models import Model

__all__ = [
    'CapabilityNamespace',
    'CapabilitySpec',
    'ProviderSpec',
    'SpecPolicy',
]  # `CapabilitySpec` and `ProviderSpec` are re-exported from _spec

DEFAULT_SCHEMA_PATH_TEMPLATE = './{stem}_schema.json'
"""Default template for schema file paths, where {stem} is replaced with the spec filename stem."""

_YAML_SCHEMA_LINE_PREFIX = '# yaml-language-server: $schema='


class ModelSpec(BaseModel, extra='forbid'):
    """A model with a configured provider, for the `model` field of an [`AgentSpec`][pydantic_ai.agent.AgentSpec].

    See [Models with a configured provider](../agent-spec.md#models-with-a-configured-provider).
    """

    name: str
    """The model name, in the `'<provider>:<model>'` form [`Agent`][pydantic_ai.agent.Agent] takes.

    Its prefix picks the model class, like `openai-chat` for
    [`OpenAIChatModel`][pydantic_ai.models.openai.OpenAIChatModel], as it does for a plain model name.
    """

    provider: ProviderSpec
    """The provider the model uses, by the class-style name of its class, like `OpenAICompatible`, or a provider name
    from a model name, like `azure` or `gateway/openai`, with its arguments."""


class AgentSpec(BaseModel):
    """Specification for constructing an Agent from a dict/YAML/JSON."""

    # $schema is included to avoid validation fails from the `$schema` key, see `_add_json_schema` below for context
    json_schema_path: str | None = Field(default=None, alias='$schema')
    model: str | ModelSpec | None = None
    name: str | None = None
    description: TemplateStr[Any] | str | None = None
    instructions: TemplateStr[Any] | str | list[TemplateStr[Any] | str] | None = None
    deps_schema: dict[str, Any] | None = None
    output_schema: dict[str, Any] | None = None
    model_settings: dict[str, Any] | None = None
    retries: int | AgentRetries | None = None
    end_strategy: EndStrategy = 'graceful'
    tool_timeout: float | None = None
    metadata: dict[str, Any] | None = None
    capabilities: list[CapabilitySpec] = []

    @classmethod
    def from_file(
        cls,
        path: Path | str,
        fmt: Literal['yaml', 'json'] | None = None,
    ) -> AgentSpec:
        """Load an agent spec from a YAML or JSON file.

        Args:
            path: Path to the file to load.
            fmt: Format of the file. If None, inferred from file extension.

        Returns:
            A new AgentSpec instance.
        """
        path = Path(path)
        fmt = _infer_fmt(path, fmt)
        # Not `encoding='utf-8-sig'`: `read_text` returns '' for a lone b'\xef' or b'\xef\xbb' instead of raising.
        content = path.read_text(encoding='utf-8').removeprefix('\ufeff')
        return cls.from_text(content, fmt=fmt)

    @classmethod
    def from_text(
        cls,
        text: str,
        fmt: Literal['yaml', 'json'] = 'yaml',
    ) -> AgentSpec:
        """Parse YAML or JSON text into an AgentSpec.

        Args:
            text: The string content to parse.
            fmt: Format of the content. Must be either 'yaml' or 'json'.

        Returns:
            A new AgentSpec instance.
        """
        if fmt == 'json':
            data = from_json(text)
        else:
            try:
                import yaml
            except ImportError:  # pragma: no cover
                # Reaching this requires PyYAML to not be installed.
                raise ImportError(
                    'PyYAML is required to load YAML agent specs. Install it with: pip install "pydantic-ai-slim[spec]"'
                ) from None
            data = yaml.safe_load(text)
        if not is_str_dict(data):
            raise UserError(f'Agent spec must parse to an object, got {type(data).__name__}')
        return cls.from_dict(data)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> AgentSpec:
        """Validate a dictionary into an AgentSpec.

        Args:
            data: Dictionary representation of the agent spec.

        Returns:
            A new AgentSpec instance.
        """
        return cls.model_validate(data)

    def to_file(
        self,
        path: Path | str,
        fmt: Literal['yaml', 'json'] | None = None,
        schema_path: Path | str | None = DEFAULT_SCHEMA_PATH_TEMPLATE,
        custom_capability_types: Sequence[type[AbstractCapability[Any]]] = (),
        capability_namespace: CapabilityNamespace | None = None,
        custom_provider_types: Sequence[type[Provider[Any]]] = (),
    ) -> None:
        """Save the agent spec to a YAML or JSON file.

        Args:
            path: Path to save the spec to.
            fmt: Format to use. If None, inferred from file extension.
            schema_path: Path to save the JSON schema to. If None, no schema will be saved.
                Can be a string template with {stem} which will be replaced with the spec filename stem.
            custom_capability_types: Custom capability classes to include in the schema.
            capability_namespace: A namespace whose capabilities to include in the schema, which
                imports every class it names.
            custom_provider_types: Custom provider classes to include in the schema.
        """
        path = Path(path)
        fmt = _infer_fmt(path, fmt)

        schema_ref: str | None = None
        if schema_path is not None:
            if isinstance(schema_path, str):
                schema_path = Path(schema_path.format(stem=path.stem))

            if not schema_path.is_absolute():
                schema_ref = str(schema_path)
                schema_path = path.parent / schema_path
            elif schema_path.is_relative_to(path.parent):
                schema_ref = str(schema_path.relative_to(path.parent))
            else:
                schema_ref = str(schema_path)
            self._save_schema(schema_path, custom_capability_types, capability_namespace, custom_provider_types)

        context: dict[str, Any] = {'use_short_form': True}
        if fmt == 'yaml':
            try:
                import yaml
            except ImportError:  # pragma: no cover
                # Reaching this requires PyYAML to not be installed.
                raise ImportError(
                    'PyYAML is required to save YAML agent specs. Install it with: pip install "pydantic-ai-slim[spec]"'
                ) from None
            dumped_data = self.model_dump(mode='json', by_alias=True, context=context, exclude_defaults=True)
            content = yaml.dump(dumped_data, sort_keys=False, allow_unicode=True)
            if schema_ref:
                content = f'{_YAML_SCHEMA_LINE_PREFIX}{schema_ref}\n{content}'
            path.write_text(content, encoding='utf-8')
        else:
            context['$schema'] = schema_ref
            json_data = self.model_dump_json(indent=2, by_alias=True, context=context, exclude_defaults=True)
            path.write_text(json_data + '\n', encoding='utf-8')

    @model_serializer(mode='wrap')
    def _add_json_schema(self, nxt: SerializerFunctionWrapHandler, info: SerializationInfo) -> dict[str, Any]:
        """Add the JSON schema path to the serialized output when provided via context."""
        context = cast(dict[str, Any] | None, info.context)
        if isinstance(context, dict) and (schema := context.get('$schema')):
            return {'$schema': schema} | nxt(self)
        return nxt(self)

    @classmethod
    def model_json_schema_with_capabilities(
        cls,
        custom_capability_types: Sequence[type[AbstractCapability[Any]]] = (),
        capability_namespace: CapabilityNamespace | None = None,
        custom_provider_types: Sequence[type[Provider[Any]]] = (),
    ) -> dict[str, Any]:
        """Generate a JSON schema for this agent spec type, including capability and provider details.

        This is useful for generating a schema that can be used to validate YAML-format agent spec files.

        Args:
            custom_capability_types: Custom capability classes to include in the schema.
            capability_namespace: A namespace whose capabilities to include in the schema, which
                imports every class it names.
            custom_provider_types: Custom provider classes to include in the schema.

        Returns:
            A dictionary representing the JSON schema.
        """
        capability_schema_types = _build_capability_schema_types(
            _capability_registry(custom_capability_types, capability_namespace).loadable()
        )
        provider_schema_types = _build_provider_schema_types(custom_provider_types)

        # Named `ModelSpec` in the schema, like the class it describes.
        model_spec_schema = create_model(
            'ModelSpec',
            __config__=ConfigDict(extra='forbid'),
            name=str,
            provider=Union[tuple(provider_schema_types)],  # pyright: ignore[reportArgumentType]  # noqa: UP007
        )

        # Build a schema-only model with the resolved capability union.
        # NOTE: This duplicates the field list from AgentSpec above. We can't inherit from
        # AgentSpec because the types intentionally differ for schema generation:
        # - TemplateStr is replaced with plain str (templates are just strings in YAML/JSON)
        # - capabilities uses a resolved Union of typed schema models instead of CapabilitySpec
        # - a model spec's provider uses a resolved Union of typed provider schemas instead of ProviderSpec
        # - extra='forbid' enables strict validation in the generated schema
        # When adding or removing fields on AgentSpec, update this class to match.
        class _AgentSpecSchema(BaseModel, extra='forbid', arbitrary_types_allowed=True):
            model: str | model_spec_schema | None = None  # pyright: ignore[reportInvalidTypeForm]
            name: str | None = None
            description: str | None = None
            instructions: str | list[str] | None = None
            deps_schema: dict[str, Any] | None = None
            output_schema: dict[str, Any] | None = None
            model_settings: ModelSettings | None = None
            retries: int | AgentRetries | None = None
            end_strategy: EndStrategy = 'graceful'
            tool_timeout: float | None = None
            metadata: dict[str, Any] | None = None
            if capability_schema_types:  # pragma: no branch
                capabilities: list[Union[tuple(capability_schema_types)]] = []  # pyright: ignore[reportUnknownVariableType, reportInvalidTypeArguments, reportInvalidTypeForm]  # noqa: UP007

        json_schema = _AgentSpecSchema.model_json_schema()
        json_schema['title'] = 'AgentSpec'
        json_schema['properties']['$schema'] = {'type': 'string'}

        # ModelSettings should allow additional properties for provider-specific settings;
        # extra='forbid' on _AgentSpecSchema propagates additionalProperties:false to nested
        # types, so we remove it from ModelSettings.
        model_settings_def: dict[str, Any] = json_schema.get('$defs', {}).get('ModelSettings', {})
        model_settings_def.pop('additionalProperties', None)

        # Inline the single-key object for each provider name, so a provider's names share its arguments' $def
        # without adding one of their own.
        defs: dict[str, Any] = json_schema['$defs']
        provider_items: list[dict[str, Any]] = defs['ModelSpec']['properties']['provider']['anyOf']
        for i, item in enumerate(provider_items):
            if (ref := item.get('$ref', '')).startswith('#/$defs/provider_spec_'):
                provider_items[i] = defs.pop(ref.removeprefix('#/$defs/'))
                provider_items[i].pop('title')
        # The built-in providers come first, from the provider table, so generating the schema imports none of them.
        provider_items[:0] = _builtin_provider_schemas(_get_custom_provider_registry(custom_provider_types), defs)
        json_schema['$defs'] = defs = dict(sorted(defs.items()))

        # Replace CapabilitySpec $refs with the capability items Union,
        # so nested capability fields (e.g. PrefixTools.capability) show
        # the same rich schema as the top-level capabilities array.
        cap_items_schema = json_schema['properties']['capabilities']['items']
        _replace_capability_spec_refs(json_schema, cap_items_schema)

        return json_schema

    @classmethod
    def _save_schema(
        cls,
        path: Path | str,
        custom_capability_types: Sequence[type[AbstractCapability[Any]]] = (),
        capability_namespace: CapabilityNamespace | None = None,
        custom_provider_types: Sequence[type[Provider[Any]]] = (),
    ) -> None:
        """Save the JSON schema for this agent spec type to a file.

        Args:
            path: Path to save the schema to.
            custom_capability_types: Custom capability classes to include in the schema.
            capability_namespace: A namespace whose capabilities to include in the schema.
            custom_provider_types: Custom provider classes to include in the schema.
        """
        path = Path(path)
        json_schema = cls.model_json_schema_with_capabilities(
            custom_capability_types, capability_namespace, custom_provider_types
        )
        schema_content = to_json(json_schema, indent=2).decode() + '\n'
        if not path.exists() or path.read_text(encoding='utf-8') != schema_content:
            path.write_text(schema_content, encoding='utf-8')


def _infer_fmt(path: Path, fmt: Literal['yaml', 'json'] | None) -> Literal['yaml', 'json']:
    """Infer the format to use for a file based on its extension."""
    if fmt is not None:
        return fmt
    suffix = path.suffix.lower()
    if suffix in {'.yaml', '.yml'}:
        return 'yaml'
    elif suffix == '.json':
        return 'json'
    raise ValueError(
        f'Could not infer format for filename {path.name!r}. Use the `fmt` argument to specify the format.'
    )


@dataclass(frozen=True, kw_only=True)
class CapabilityNamespace:
    """Where the capability names in an agent spec resolve to classes.

    A spec names a capability by its bare class name, such as `- Coder: {}`, and never by an import
    path, so the caller decides which class each name means. A name resolves in the first of these
    tiers that has it, in this order: `types`, `names`, `entry_points`, `modules`, then the built-in
    capabilities. A higher tier deliberately overrides a lower one, including a built-in, except that
    `entry_points`, which installed packages fill rather than the caller, can only add names: an entry
    point named like a built-in is ignored with a warning naming its package. Two different classes for
    one name within a single tier raise an error: for `entry_points`, only when a spec uses that name, as
    does an installed entry point that fails to load. Neither appears in the generated JSON schema.

    `names` and `entry_points` only point at a `module:attribute` target, and nothing is imported
    until a spec actually uses that name. `modules` are imported when the namespace is used, since
    finding the capabilities in a module means importing it.
    """

    types: Sequence[type[AbstractCapability[Any]]] = ()
    """Capability classes, as passed to `custom_capability_types`."""

    names: Mapping[str, str] = field(default_factory=dict[str, str])
    """Capability names mapped to the `module:attribute` target of their class, for example
    `{'Coder': 'pydantic_ai_harness.coder:Coder'}`."""

    entry_points: str | None = None
    """An [entry point](https://packaging.python.org/en/latest/specifications/entry-points/) group
    whose entries map capability names to `module:attribute` targets, so every installed package can
    contribute to it. Packages that publish capabilities register them in `'pydantic_ai.capabilities'`."""

    modules: Sequence[str] = ()
    """Modules whose capability classes are all made available: those listed in the module's
    `__all__`, or else the public ones it defines itself."""


CapabilityArgumentCheck: TypeAlias = 'type[BaseModel] | Callable[[dict[str, Any]], dict[str, Any]]'
"""What a `SpecPolicy` checks a capability's spec arguments with: see `SpecPolicy.config`."""


@dataclass(frozen=True, kw_only=True)
class SpecPolicy:
    """Which capabilities an agent spec may load, and with which arguments, for the code loading it.

    A [`CapabilityNamespace`][pydantic_ai.agent.CapabilityNamespace] decides what each capability name in
    a spec means; a policy decides what the caller allows, so one process can load specs from callers it
    trusts differently. Pass it as `spec_policy` to
    [`Agent.from_spec`][pydantic_ai.agent.Agent.from_spec] or
    [`Agent.from_file`][pydantic_ai.agent.Agent.from_file]. It applies to every capability in the spec,
    including ones nested in another, like the capability [`PrefixTools`][pydantic_ai.capabilities.PrefixTools]
    wraps.

    A capability the policy doesn't allow raises a [`UserError`][pydantic_ai.exceptions.UserError] before
    anything is imported for it, as long as its name resolves to a `module:attribute` target: through
    `names` or `entry_points`, or as a built-in or a class passed in. A capability from `modules` is
    checked after its module is imported, since finding it meant importing the module.
    """

    allow: Sequence[str] | None = None
    """Patterns for the `module:attribute` targets that capability names may resolve to, or `None` to allow
    any. `*` matches within one part of the target, not across a `.` or `:`, `?` matches one character
    within a part, and `**` matches across parts:
    `pydantic_ai.capabilities:*` allows the built-in capabilities, and `my_package.**:*` every capability in
    `my_package`'s submodules. A built-in capability's target is `pydantic_ai.capabilities:<Name>`, and a
    class's is the module that defines it and its name."""

    config: Mapping[str, CapabilityArgumentCheck] = field(default_factory=dict[str, CapabilityArgumentCheck])
    """Checks for the arguments a spec gives a capability, by capability name.

    A Pydantic model validates them, and all of its fields, dumped to JSON-compatible values and defaults
    included, are what the capability gets, so a field defaulting to `None` passes `None` explicitly: set
    `extra='forbid'` on it to refuse arguments it doesn't list. Type a secret field, like an `MCP` token, as
    `str` rather than `SecretStr`: the JSON dump masks a `SecretStr`, and the capability would get the mask. A
    function gets them as a dict of keyword arguments and returns the ones to use, or raises a `ValueError` or
    `TypeError` to refuse them. Arguments given positionally are passed by the names of the capability's
    `from_spec` parameters. A checked capability's arguments can't be `{{ ... }}` templates, which render per run,
    after the check. A name always resolves to a class of that name, so a check for `MCP` applies to `MCP`
    whichever target it's loaded from. A name that isn't a capability the spec can load raises a `UserError`."""

    def __post_init__(self) -> None:
        # A bare string is a `Sequence[str]` of its characters, which would refuse every target.
        if isinstance(self.allow, str):
            raise TypeError(f'`allow` takes a list of patterns, not a string: use `[{self.allow!r}]`.')

    @classmethod
    def strict(
        cls, *, allow: Sequence[str] = (), config: Mapping[str, CapabilityArgumentCheck] | None = None
    ) -> SpecPolicy:
        """A policy that allows only the built-in capabilities that shape the model's requests.

        It allows the built-ins that can't pick a model, a network endpoint or a way onto this machine, and
        nothing else. That leaves out `MCP`, `NativeTool` and `WebFetch`, which connect to what the spec names;
        `ModelFallback`, `FileUnderstanding`, `ImageGeneration` and `XSearch`, which take the models to call;
        `LocalWorkspace` and `WindowsWorkspace`, which run commands here; `Instrumentation`, which decides
        where traces go; `WebSearch`, whose local fallback searches from this machine; `SetToolMetadata`, which
        can change metadata an approval check reads; `BatchModelRequests`, which uploads requests to a
        provider's files API; `Caching`, which could override the application's cache opt-out;
        `ReinjectSystemPrompt`, which could strip or replace trusted system prompts; `Citations` and `Thinking`,
        whose settings take precedence over the application's own and could turn on what reaches the client
        (document excerpts, readable reasoning); and `RaiseContentFilterError`, whose error carries the model's raw
        response. A built-in added later isn't allowed until it's added here.

        `RetryOnModelErrors` is allowed, but a spec can't make it retry a `ContentFilterError`: the refusal is
        the model's answer, and a retry would resubmit the request until the provider stops refusing it. Pass
        your own `config` check for `RetryOnModelErrors` to replace that one.

        Args:
            allow: More patterns to allow on top of these built-ins, for example `'pydantic_ai.capabilities:MCP'`
                together with a `config` check of the servers you trust.
            config: Checks for the arguments of capabilities, as in
                [`config`][pydantic_ai.agent.SpecPolicy.config]. A check for `RetryOnModelErrors` replaces the
                one that refuses `retry_on: ContentFilterError`.
        """
        if isinstance(allow, str):
            raise TypeError(f'`allow` takes a list of patterns, not a string: use `[{allow!r}]`.')
        return cls(
            allow=[*(f'pydantic_ai.capabilities:{name}' for name in _STRICT_BUILT_INS), *allow],
            config={'RetryOnModelErrors': _refuse_retrying_refusals, **(config or {})},
        )


def _refuse_retrying_refusals(arguments: dict[str, Any]) -> dict[str, Any]:
    """The strict preset's check for `RetryOnModelErrors`: a refusal ends the run, as the application expects."""
    retry_on: object = arguments.get('retry_on')
    if retry_on == 'ContentFilterError' or (
        isinstance(retry_on, Sequence) and not isinstance(retry_on, str) and 'ContentFilterError' in retry_on
    ):
        raise ValueError('`retry_on` may not include `ContentFilterError`: a refusal should end the run')
    return arguments


def _admit(policy: SpecPolicy, name: str, target: str) -> None:
    if policy.allow is not None and not any(_target_pattern(pattern).fullmatch(target) for pattern in policy.allow):
        raise UserError(
            f'Capability {name!r} resolves to `{target}`, which the spec policy does not allow.'
            f' Allowed: {list(policy.allow)}.'
        )


def _checked_arguments(
    policy: SpecPolicy, name: str, cls: type[AbstractCapability[Any]], spec: CapabilitySpec
) -> CapabilitySpec:
    check = policy.config.get(name)
    if check is None:
        return spec
    from pydantic_ai.capabilities.abstract import AbstractCapability

    # The default `from_spec` takes `*args, **kwargs` and passes them to the class, so its parameters are the class's.
    uses_default = next(c for c in cls.__mro__ if 'from_spec' in c.__dict__) is AbstractCapability
    if not _expands_within((spec.args, spec.kwargs), _MAX_CHECKED_ARGUMENT_VALUES):
        raise UserError(
            f'Capability {name!r} has arguments that expand to more than {_MAX_CHECKED_ARGUMENT_VALUES} values'
            ' or refer to themselves, which the spec policy does not check.'
        )
    if _has_template((spec.args, spec.kwargs)):
        raise UserError(
            f'Capability {name!r} has a `{{{{ ... }}}}` template in its arguments, which the spec'
            ' policy checks: a template renders per run, after the check, so it is not allowed here.'
        )
    try:
        # Arguments the capability doesn't take are refused here, like ones the check refuses.
        arguments = _keyword_arguments(cls if uses_default else cls.from_spec, spec)
        if isinstance(check, type) and issubclass(check, BaseModel):
            # Every field, defaults included: a policy model's default is a value it chose, not one it left open.
            checked = check.model_validate(arguments).model_dump(mode='json')
        else:
            checked = check(arguments)
    except ValidationError as e:
        # Pydantic's own message quotes the rejected input, such as a token, so only the failing fields are named, and
        # the error isn't chained, for a traceback that logs it would repeat what it holds.
        fields = ', '.join(
            f'`{".".join(str(part) for part in error["loc"] if isinstance(part, str | int))}` ({error["type"]})'
            for error in e.errors(include_input=False, include_url=False)
        )
        raise UserError(
            f'The spec policy does not allow the arguments of capability {name!r}: invalid {fields}.'
        ) from None
    except (ValueError, TypeError) as e:
        raise UserError(f'The spec policy does not allow the arguments of capability {name!r}: {e}') from e
    if not isinstance(checked, dict):
        raise UserError(
            f'The spec policy check for capability {name!r} returned {type(checked).__name__},'
            ' not a dict of keyword arguments.'
        )
    # Checked again as the capability will get it: a check can turn bytes or another value into a template.
    if _has_template(checked):
        raise UserError(
            f'Capability {name!r} has a `{{{{ ... }}}}` template in its checked arguments, which is not allowed.'
        )
    return CapabilitySpec.model_construct(name=spec.name, arguments=checked)


_STRICT_BUILT_INS = (
    'IncludeToolReturnSchemas',
    'NativeCompaction',
    'PrefixTools',
    'RetryOnModelErrors',
    'ToolSearch',
)
"""The built-in capabilities `SpecPolicy.strict()` allows."""


def _keyword_arguments(target: Callable[..., Any], spec: CapabilitySpec) -> dict[str, Any]:
    """The spec's arguments by parameter name, with `**kwargs` ones at the top level, as `target` would take them."""
    signature = inspect.signature(target)
    arguments: dict[str, Any] = {}
    for parameter, value in signature.bind_partial(*spec.args, **spec.kwargs).arguments.items():
        kind = signature.parameters[parameter].kind
        if kind is inspect.Parameter.VAR_KEYWORD:
            arguments.update(value)
        elif kind in (inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.VAR_POSITIONAL):
            raise TypeError(f'a checked capability takes keyword arguments only, and `{parameter}` is positional-only')
        else:
            arguments[parameter] = value
    return arguments


@functools.cache
def _target_pattern(pattern: str) -> re.Pattern[str]:
    parts = re.split(r'(\*\*|\*|\?)', pattern)
    wildcards = {'**': '.*', '*': '[^.:]*', '?': '[^.:]'}
    return re.compile(''.join(wildcards.get(part, re.escape(part)) for part in parts))


_MAX_CHECKED_ARGUMENT_VALUES = 100_000
"""How many values a checked capability's arguments may expand to, counting each reference to a YAML alias."""


def _expands_within(value: Any, limit: int) -> bool:
    """Whether `value` expands to at most `limit` values and has no cycle.

    A check validates and dumps the arguments as a tree, copying a shared object once per reference, so a
    few YAML anchors can expand to far more values than the spec text holds. Sizes are counted once per
    object, so this takes time in proportion to the objects, not to what they expand to.
    """
    sizes: dict[int, int] = {}
    in_progress: set[int] = set()
    pending: list[tuple[Any, bool]] = [(value, False)]
    while pending:
        item, children_counted = pending.pop()
        children = _children_to_count(item, sizes, children_counted)
        if children is None:
            continue
        if children_counted:
            in_progress.discard(id(item))
            sizes[id(item)] = 1 + sum(sizes.get(id(child), 1) for child in children)
            if sizes[id(item)] > limit:
                return False
        elif id(item) in in_progress:
            return False  # A cycle: it would expand forever.
        else:
            in_progress.add(id(item))
            pending.append((item, True))
            pending.extend((child, False) for child in children)
    return True


def _children_to_count(item: Any, sizes: dict[int, int], children_counted: bool) -> Collection[Any] | None:
    """The children of `item` that still need counting, or `None` for a scalar or an object already counted.

    An object already counted is skipped before its children are copied: copying them costs its width for
    every reference to it.
    """
    if not children_counted and id(item) in sizes:
        return None
    return _template_children(item)


def _has_template(value: Any) -> bool:
    # YAML anchors and aliases make the arguments a graph that shares objects, so each container is
    # visited once: walking every path through it can take exponential time.
    seen: set[int] = set()
    pending = [value]
    while pending:
        item = pending.pop()
        if _is_template(item):
            return True
        if id(item) not in seen and (children := _template_children(item)) is not None:
            seen.add(id(item))
            pending.extend(children)
    return False


def _is_template(item: Any) -> bool:
    if isinstance(item, TemplateStr):
        # A check can return one directly; it renders per run like a `{{ ... }}` string.
        return True
    if isinstance(item, str):
        return '{{' in item
    if isinstance(item, bytes):
        # YAML's `!!binary` gives bytes, which a `str` field decodes.
        return b'{{' in item
    return False


def _template_children(item: Any) -> Collection[Any] | None:
    if isinstance(item, Mapping):
        # A key can be a template too, for a capability that takes a mapping of templates.
        mapping = cast(Mapping[Any, Any], item)
        return [*mapping.keys(), *mapping.values()]
    if isinstance(item, list | tuple | set | frozenset):
        return cast(Collection[Any], item)
    return None


@dataclass(frozen=True)
class _Clash:
    """Two different installed capabilities under one name: an error only for a spec that uses the name."""

    message: str


_Target = Union['type[AbstractCapability[Any]]', str, _Clash]
"""A registry entry: a class, the `module:attribute` target it is imported from on first use, or a clash."""


class _CapabilityRegistry(Mapping[str, 'type[AbstractCapability[Any]]']):
    """A capability registry whose `module:attribute` entries are imported on first lookup.

    A clashing name is left out of iteration, so the JSON schema and the "Valid choices" of an error
    skip it, but looking it up raises the clash.
    """

    def __init__(self, entries: dict[str, _Target], installed: frozenset[str] = frozenset()) -> None:
        self._entries = entries
        # The targets as configured, which a lookup doesn't replace: a class re-exported from a package's
        # `__init__` keeps the package's target, not that of the module defining it.
        self._targets = {name: entry for name, entry in entries.items() if isinstance(entry, str)}
        # Names whose entry comes from an installed entry point, which the caller did not write.
        self._installed = installed

    def __getitem__(self, name: str) -> type[AbstractCapability[Any]]:
        entry = self._entries[name]
        if isinstance(entry, _Clash):
            raise ValueError(entry.message)
        if isinstance(entry, str):
            entry = _resolve_capability_target(name, entry)
            self._entries[name] = entry
        return entry

    def __contains__(self, name: object) -> bool:
        # `Mapping.__contains__` would look the name up, importing its target.
        return isinstance(name, str) and name in self._entries and not isinstance(self._entries[name], _Clash)

    def __iter__(self) -> Iterator[str]:
        return (name for name, entry in self._entries.items() if not isinstance(entry, _Clash))

    def __len__(self) -> int:
        return sum(1 for _ in self)

    def target(self, name: str) -> str:
        """The `module:attribute` target `name` resolves to, without importing it."""
        if (target := self._targets.get(name)) is not None:
            return target
        entry = self._entries[name]
        # Only called for a name the registry contains, which a clash isn't, and a target is in `_targets`.
        assert not isinstance(entry, _Clash | str)
        return _class_target(entry)

    def loadable(self) -> dict[str, type[AbstractCapability[Any]]]:
        """Every capability, imported, for the JSON schema.

        An installed entry point that fails to load is left out, like a clash: it raises only when a spec
        uses its name. A target the caller wrote still raises here.
        """
        loaded: dict[str, type[AbstractCapability[Any]]] = {}
        for name in self:
            try:
                loaded[name] = self[name]
            except ValueError:
                if name not in self._installed:
                    raise
        return loaded


def _class_target(cls: type[AbstractCapability[Any]]) -> str:
    """A class's `module:attribute` target: `pydantic_ai.capabilities:<Name>` for a built-in it exports."""
    import pydantic_ai.capabilities

    if getattr(pydantic_ai.capabilities, cls.__name__, None) is cls:
        return f'pydantic_ai.capabilities:{cls.__name__}'
    return f'{cls.__module__}:{cls.__qualname__}'


def _validate_capability_type(cls: object) -> type[AbstractCapability[Any]]:
    from pydantic_ai.capabilities.abstract import AbstractCapability

    if not (isinstance(cls, type) and issubclass(cls, AbstractCapability)):
        raise ValueError(f'All custom capability classes must be subclasses of AbstractCapability, but {cls} is not')
    if '__dataclass_fields__' not in cls.__dict__:
        raise ValueError(f'All custom capability classes must be decorated with `@dataclass`, but {cls} is not')
    return cast('type[AbstractCapability[Any]]', cls)


def _resolve_capability_target(name: str, target: str) -> type[AbstractCapability[Any]]:
    try:
        cls = _validate_capability_type(pkgutil.resolve_name(target))
    except Exception as e:
        # Importing a third-party module can raise anything, from a version check to a `SyntaxError`.
        raise ValueError(f'Capability {name!r} could not be loaded from `{target}`: {e}') from e
    if cls.get_serialization_name() != name:
        raise ValueError(
            f'Capability {name!r} points at `{target}`, whose serialization name is'
            f' {cls.get_serialization_name()!r}, not {name!r}'
        )
    return cls


def _module_capability_types(module_name: str) -> list[type[AbstractCapability[Any]]]:
    from pydantic_ai.capabilities.abstract import AbstractCapability

    try:
        module = importlib.import_module(module_name)
    except Exception as e:
        # As for a `module:attribute` target, an import can raise anything, from a version check to a `SyntaxError`.
        raise ValueError(f'Capability module `{module_name}` could not be imported: {e}') from e
    exported: Sequence[str] | None = getattr(module, '__all__', None)
    # An empty `__all__` exports nothing. Without one, only the public classes the module defines count:
    # one it imports, like a built-in it wraps, is another module's to offer.
    attribute_names: list[str] = list(
        exported
        if exported is not None
        else (
            n
            for n, value in vars(module).items()
            if not n.startswith('_') and getattr(value, '__module__', None) == module.__name__
        )
    )
    found: dict[type[AbstractCapability[Any]], None] = {}
    for attribute_name in attribute_names:
        value = getattr(module, attribute_name, None)
        if (
            isinstance(value, type)
            and issubclass(value, AbstractCapability)
            and '__dataclass_fields__' in value.__dict__
            and value.get_serialization_name() is not None
        ):
            found[value] = None
    return list(found)


def _named_tier(items: Sequence[tuple[str, _Target]], label: str, *, lazy: bool = False) -> dict[str, _Target]:
    """One tier's entries by name. Two different ones under a name raise, or with `lazy`, raise on lookup."""
    tier: dict[str, _Target] = {}
    for name, entry in items:
        existing = tier.get(name)
        if existing is None or existing == entry or isinstance(existing, _Clash):
            tier.setdefault(name, entry)
            continue
        message = f'Two different capabilities are named {name!r} in {label}: `{existing}` and `{entry}`'
        if not lazy:
            raise ValueError(message)
        tier[name] = _Clash(message)
    return tier


def get_capability_registry(
    custom_types: Sequence[type[AbstractCapability[Any]]] = (),
    namespace: CapabilityNamespace | None = None,
) -> Mapping[str, type[AbstractCapability[Any]]]:
    """Create a registry of capability types from the built-ins, `custom_types` and a `namespace`."""
    return _capability_registry(custom_types, namespace)


def _capability_registry(
    custom_types: Sequence[type[AbstractCapability[Any]]] = (),
    namespace: CapabilityNamespace | None = None,
) -> _CapabilityRegistry:
    from pydantic_ai.capabilities import CAPABILITY_TYPES

    namespace = namespace or CapabilityNamespace()
    types = build_registry(
        # The same class passed through both doors is one capability, as in the other tiers.
        custom_types=[_validate_capability_type(cls) for cls in dict.fromkeys((*custom_types, *namespace.types))],
        defaults=(),
        get_name=lambda cls: cls.get_serialization_name(),
        label='capability',
    )
    modules_tier = _modules_tier(namespace.modules)
    # Each built-in under its own serialization name, as the registry has always read it, rather than under
    # whatever key it was registered with in `CAPABILITY_TYPES`.
    built_ins: dict[str, _Target] = {
        name: cls for cls in CAPABILITY_TYPES.values() if (name := cls.get_serialization_name()) is not None
    }
    # A built-in name the caller already settled in `types` or `names` is theirs, so an entry point under it
    # changes nothing and needs no warning.
    contested = built_ins.keys() - types.keys() - namespace.names.keys()
    entry_point_tier = (
        _entry_point_tier(namespace.entry_points, contested) if namespace.entry_points is not None else {}
    )

    # Fill from the highest tier down, so a name keeps the first tier that has it. Without a namespace,
    # that is the order the registry always had: custom types, then the built-ins.
    entries: dict[str, _Target] = dict(types)
    for tier in (namespace.names, entry_point_tier, modules_tier, built_ins):
        for name, entry in tier.items():
            entries.setdefault(name, entry)
    # The entry point names no higher tier the caller wrote overrides.
    installed = frozenset(entry_point_tier.keys() - types.keys() - namespace.names.keys())
    return _CapabilityRegistry(entries, installed)


def _modules_tier(modules: Sequence[str]) -> dict[str, _Target]:
    return _named_tier(
        [
            (name, cls)
            for module_name in modules
            for cls in _module_capability_types(module_name)
            if (name := cls.get_serialization_name()) is not None
        ],
        '`modules`',
    )


def _entry_point_tier(group: str, protected_names: Collection[str]) -> dict[str, _Target]:
    """The group's entry points by name, without any that would replace a built-in capability.

    Installed packages fill this tier, not the caller, so they can add capability names but never change
    what a built-in name means: an entry point named like one is ignored with a warning naming its package.
    Overriding a built-in stays something the caller does on purpose, through `types` or `names`.
    """
    entries: list[tuple[str, _Target]] = []
    for ep in importlib.metadata.entry_points(group=group):
        if ep.name in protected_names:
            package = ep.dist.name if ep.dist is not None else 'an unknown package'
            warnings.warn(
                f'Ignoring the {ep.name!r} capability entry point in the {group!r} group from {package!r}: '
                f'entry points can add capabilities but not replace the built-in {ep.name!r}. '
                'To use it anyway, list it in `CapabilityNamespace.names` or `types`.',
                UserWarning,
                stacklevel=2,
            )
            continue
        # `module:attr` without any `[extras]` suffix, which `EntryPoint.load()` ignores too. An entry point can
        # name a bare module, which then fails as "not a capability"; typeshed types `attr` as `str`, but it is
        # `None` for a bare module.
        entries.append((ep.name, f'{ep.module}:{ep.attr}' if ep.attr else ep.module))
    return _named_tier(
        entries,
        f'the `{group}` entry points',
        # Installed packages fill this tier, not the caller, so a clash breaks only specs that use the name.
        lazy=True,
    )


class CapabilitySpecContext:
    """Holds the registry, instantiation callback and policy for the current spec-loading scope."""

    __slots__ = ('registry', 'instantiate', 'policy')

    def __init__(
        self,
        registry: _CapabilityRegistry,
        instantiate: Callable[
            [type[AbstractCapability[Any]], tuple[Any, ...], dict[str, Any]], AbstractCapability[Any]
        ],
        policy: SpecPolicy | None = None,
    ) -> None:
        self.registry = registry
        self.instantiate = instantiate
        self.policy = policy
        if policy is not None and (unknown := sorted(name for name in policy.config if name not in registry)):
            # A misspelled name would otherwise leave its capability loading unchecked.
            raise UserError(
                f'The spec policy has `config` checks for {unknown}, which are not capabilities this spec can'
                f' load. Valid choices: {list(registry)}.'
            )

    def load(self, spec: CapabilitySpec) -> AbstractCapability[Any]:
        """Load a capability, top-level or nested, checking it against the policy first.

        The target is checked before the registry imports it, and the arguments before templates in them
        are compiled.
        """
        from pydantic_ai._spec import load_from_registry

        if self.policy is not None and spec.name in self.registry:
            _admit(self.policy, spec.name, self.registry.target(spec.name))
            spec = _checked_arguments(self.policy, spec.name, self.registry[spec.name], spec)
        return load_from_registry(
            self.registry,
            spec,
            label='capability',
            custom_types_param=('custom_capability_types', 'capability_namespace'),
            instantiate=self.instantiate,
        )


capability_spec_context: ContextVar[CapabilitySpecContext | None] = ContextVar('capability_spec_context', default=None)


def load_capability_from_nested_spec(spec: CapabilitySpec | dict[str, Any] | str) -> AbstractCapability[Any]:
    """Load a capability from a nested spec, reusing the current spec-loading context.

    When called inside `Agent.from_spec()` or `Agent._resolve_spec()`, this uses the same
    registry (including custom capability types) and template context as the outer loading.
    When called outside a spec-loading context, falls back to the default registry.

    This is intended for use in `from_spec()` methods of wrapper capabilities like
    [`PrefixTools`][pydantic_ai.capabilities.PrefixTools] that need to instantiate
    a nested capability from a spec argument.
    """
    from pydantic_ai._spec import load_from_registry

    cap_spec = spec if isinstance(spec, CapabilitySpec) else CapabilitySpec.model_validate(spec)
    ctx = capability_spec_context.get()
    if ctx is not None:
        return ctx.load(cap_spec)
    else:
        return load_from_registry(
            get_capability_registry(),
            cap_spec,
            label='capability',
            custom_types_param=('custom_capability_types', 'capability_namespace'),
            instantiate=lambda cap_cls, args, kwargs: cap_cls.from_spec(*args, **kwargs),
        )


def _build_capability_schema_types(registry: Mapping[str, type[Any]]) -> list[Any]:
    """Build a list of schema types for capabilities from a registry."""
    return build_schema_types(registry, get_schema_target=_capability_schema_target)


def _capability_schema_target(cls: type[Any]) -> Any:
    """The callable whose parameters the agent spec schema publishes for `cls`."""
    if 'from_spec' in cls.__dict__:
        return cls.from_spec
    # When from_spec is not overridden, it delegates to cls(*args, **kwargs).
    # Use __init__ directly so build_schema_types sees the actual parameter types.
    try:
        get_function_type_hints(cls.__init__)
        return cls.__init__
    except (NameError, TypeError, AttributeError):
        pass
    # build_schema_types resolves the hints of an `__init__` that `@dataclass` generated one parameter at a time, so a
    # hint that doesn't resolve (e.g. a TYPE_CHECKING import) leaves only its own parameter unannotated. Any other
    # `__init__` may take parameters its signature doesn't show. Fall back to from_spec, which publishes only the name,
    # if a superclass overrides it (perhaps as a `staticmethod`), the `__init__` isn't generated, or the spec forms
    # can't be built.
    from pydantic_ai.capabilities.abstract import AbstractCapability

    overridden = getattr(cls.from_spec, '__func__', None) is not AbstractCapability.from_spec.__func__
    if overridden or not has_generated_dataclass_init(cls):
        return cls.from_spec
    # Any exception while building the spec forms keeps the class on from_spec, not only the ones a hint is known to
    # raise: its name-only entry always builds.
    try:
        schema_types = build_schema_types({cls.__name__: cls}, get_schema_target=lambda _: cls.__init__)
        # The agent spec schema finds its `ModelSettings` and `CapabilitySpec` definitions by name, and a type sharing
        # one of their names renames both.
        agent_spec_types = TypeAdapter(
            tuple[ModelSettings, CapabilitySpec], config=ConfigDict(arbitrary_types_allowed=True)
        )
        _, combined = TypeAdapter.json_schemas(
            [
                ('agent_spec', 'validation', agent_spec_types),
                *((index, 'validation', TypeAdapter(schema_type)) for index, schema_type in enumerate(schema_types)),
            ]
        )
    except Exception:
        return cls.from_spec
    if schema_types and all(name in combined['$defs'] for name in ('ModelSettings', 'CapabilitySpec')):
        return cls.__init__
    return cls.from_spec


def _replace_capability_spec_refs(schema: dict[str, Any], cap_items_schema: dict[str, Any]) -> None:
    """Walk the schema and replace any $ref to CapabilitySpec with the capability items Union."""
    cap_ref = '#/$defs/CapabilitySpec'

    if schema.get('$ref') == cap_ref:
        schema.clear()
        schema.update(cap_items_schema)
        return
    for value in schema.values():
        if isinstance(value, dict):
            _replace_capability_spec_refs(cast(dict[str, Any], value), cap_items_schema)
        elif isinstance(value, list):
            for item in value:  # pyright: ignore[reportUnknownVariableType]
                if isinstance(item, dict):
                    _replace_capability_spec_refs(cast(dict[str, Any], item), cap_items_schema)

    # Clean up the CapabilitySpec $def entry
    defs: dict[str, Any] = schema.get('$defs', {})
    defs.pop('CapabilitySpec', None)


_SPEC_PROVIDERS_BY_NAME: dict[str, SpecProvider] = {
    name: provider for provider in SPEC_PROVIDERS for name in provider.names
}
"""The built-in providers a spec takes, by each provider name that resolves to them.

The table in `_spec_providers` is generated from the providers' signatures by `scripts/generate_spec_providers.py`,
which lists the names a spec takes and those it leaves out.
"""

_SPEC_PROVIDERS_BY_CLASS_KEY: dict[str, SpecProvider] = {provider.class_key: provider for provider in SPEC_PROVIDERS}
"""The built-in providers a spec takes, by the class-style name of their class."""


@with_config(ConfigDict(extra='forbid'))
class EnvVar(TypedDict):
    """A reference to an environment variable, which is read when the model is built."""

    env: str
    """The name of the environment variable."""


def model_from_spec(model: str | ModelSpec, custom_provider_types: Sequence[type[Provider[Any]]] = ()) -> Model | str:
    """Turn a spec's model into what `Agent` takes: a model name stays a name, and a model spec is built.

    Building a model spec creates its provider, reading the environment variables its arguments reference.

    Raises:
        UserError: If the model spec is invalid, an environment variable it references is not set,
            or its provider can't be used with its model class.
    """
    if isinstance(model, str):
        return model

    from pydantic_ai.models import infer_model, parse_model_id
    from pydantic_ai.providers import infer_provider_class

    provider_name, _ = parse_model_id(model.name)
    if provider_name is None:
        raise UserError(f'A model spec `name` must have the form `<provider>:<model>`, got {model.name!r}.')
    try:
        default_provider_class = infer_provider_class(provider_name)
    except ValueError:
        raise UserError(f'Unknown model: {model.name}') from None

    provider = _load_provider(model.provider, custom_provider_types)
    client_types = _provider_client_types(type(provider))
    default_client_types = _provider_client_types(default_provider_class)
    if (
        client_types is not None
        and default_client_types is not None
        and not all(issubclass(client_type, default_client_types) for client_type in client_types)
    ):
        raise UserError(
            f'Provider {model.provider.name!r} ({type(provider).__name__}) cannot be used with model {model.name!r},'
            f' which needs a provider like `{default_provider_class.__name__}`.'
        )
    return infer_model(model.name, provider_factory=lambda _: provider)


def _load_provider(spec: ProviderSpec, custom_provider_types: Sequence[type[Provider[Any]]]) -> Provider[Any]:
    """Create the provider a provider spec describes, reading the environment variables its secret arguments reference."""
    name = spec.name
    if spec.args:
        raise UserError(f'The arguments of provider {name!r} in a spec must be given by name, as an object.')

    custom_registry = _get_custom_provider_registry(custom_provider_types)
    target: Callable[..., Provider[Any]]
    if name in custom_registry:
        target = _provider_spec_factory(custom_registry[name])
        params = _provider_spec_params(_provider_spec_target(custom_registry[name]))
    elif name.startswith('gateway/'):
        target = functools.partial(_gateway_provider_from_spec, name.removeprefix('gateway/'))
        params = _provider_spec_params(_gateway_provider_from_spec)
    else:
        spec_provider = _SPEC_PROVIDERS_BY_NAME.get(name) or _SPEC_PROVIDERS_BY_CLASS_KEY.get(name)
        if spec_provider is None:
            valid_names = [*custom_registry, *_SPEC_PROVIDERS_BY_CLASS_KEY, *_SPEC_PROVIDERS_BY_NAME]
            raise UserError(
                f'Provider {name!r} is not a built-in provider or in the provided `custom_provider_types`.'
                f' Valid choices: {valid_names}, or `gateway/<upstream provider>`.'
            )
        provider_class = _builtin_provider_class(spec_provider)
        target = _provider_spec_factory(provider_class)
        params = _provider_spec_params(_provider_spec_target(provider_class))

    # An argument the provider doesn't take is left for the validation below to report as unknown.
    kwargs = {
        param: _resolve_env_var(name, param, value, secret=_is_secret_type(params[param][0]))
        if param in params
        else value
        for param, value in spec.kwargs.items()
    }
    params_typed_dict, _ = _provider_params_typed_dict(params, 'ProviderArguments', for_schema=False)
    try:
        kwargs = TypeAdapter(params_typed_dict).validate_python(kwargs)
    except ValidationError as e:
        raise UserError(f'Invalid arguments for provider {name!r}: {e}') from e
    return target(**kwargs)


def _gateway_provider_from_spec(
    upstream_provider: str,
    /,
    *,
    route: str | None = None,
    api_key: SecretStr | None = None,
    base_url: str | None = None,
) -> Provider[Any]:
    """Create a Gateway provider from the arguments in a spec, which can't set a client."""
    from pydantic_ai.providers.gateway import gateway_provider

    return gateway_provider(upstream_provider, route=route, api_key=api_key, base_url=base_url)


def _resolve_env_var(provider: str, param: str, value: Any, *, secret: bool) -> Any:
    """The value for a provider argument, reading the environment variable a secret argument references."""
    is_env_var = is_str_dict(value) and value.keys() == {'env'} and isinstance(value['env'], str)
    if not secret:
        if is_env_var:
            raise UserError(
                f'Argument {param!r} of provider {provider!r} is not a secret, so it cannot be read from an environment variable.'
            )
        return value
    if value is None:
        return None
    if not is_env_var:
        raise UserError(
            f'Argument {param!r} of provider {provider!r} is a secret, so a spec can only reference an environment'
            ' variable for it, as `{env: VAR_NAME}`.'
        )
    env_var = cast(str, value['env'])
    if not (secret_value := os.environ.get(env_var)):
        raise UserError(
            f'The environment variable {env_var!r} referenced by argument {param!r} of provider {provider!r} is not set or empty.'
        )
    return SecretStr(secret_value)


def _builtin_provider_class(spec_provider: SpecProvider) -> type[Provider[Any]]:
    """Import the built-in provider class a spec provider names, and only that one."""
    provider_class = getattr(importlib.import_module(spec_provider.module), spec_provider.attribute)
    assert isinstance(provider_class, type) and issubclass(provider_class, Provider)
    return cast(type[Provider[Any]], provider_class)


def _package_installed(package: str) -> bool:
    """Whether a package is installed, found without importing it."""
    try:
        return importlib.util.find_spec(package) is not None
    except ModuleNotFoundError:  # A parent package of a dotted name isn't installed.
        return False


def _get_custom_provider_registry(
    custom_types: Sequence[type[Provider[Any]]],
) -> Mapping[str, type[Provider[Any]]]:
    """Create a registry of custom provider types by their class-style names."""

    def _validate_provider(cls: type[Provider[Any]]) -> None:
        if not issubclass(cls, Provider):
            raise ValueError(f'All custom provider classes must be subclasses of Provider, but {cls} is not')
        name = cls.get_serialization_name()
        if name is not None and (name in _SPEC_PROVIDERS_BY_NAME or name.startswith('gateway/')):
            raise ValueError(
                f'Custom provider class {cls.__name__} has the name {name!r}, which is a provider name.'
                ' Custom providers need class-style names, like the default derived from the class name.'
            )

    return build_registry(
        custom_types=custom_types,
        defaults=(),
        get_name=lambda cls: cls.get_serialization_name(),
        label='provider',
        validate=_validate_provider,
    )


def _provider_client_types(provider_class: type[Provider[Any]]) -> tuple[type[Any], ...] | None:
    """The client classes in the `Provider[...]` base of a provider class, or `None` if it doesn't declare classes.

    A union of client types, like `AnthropicProvider`'s, gives each of its members. A type variable, a forward reference
    or a parametrized type isn't a class to compare, so it makes the client types unknown.
    """
    client_type: Any = next(
        (
            get_args(base)[0]
            for cls in provider_class.__mro__
            for base in cls.__dict__.get('__orig_bases__', ())
            if get_origin(base) is Provider
        ),
        Any,
    )
    if client_type is Any:
        return None
    client_types = get_args(client_type) or (client_type,)
    return client_types if all(isinstance(member, type) for member in client_types) else None


def _provider_spec_target(provider_class: type[Provider[Any]]) -> Callable[..., Any]:
    """The function whose parameters are a provider's spec arguments: `from_spec` or `__init__`.

    It's whichever of the two the class, or else its nearest superclass, defines, so a subclass that only redefines
    `__init__` doesn't take the spec arguments of a `from_spec` it inherits, like `OpenAICompatibleProvider`'s.
    """
    defining = next(
        cls for cls in provider_class.__mro__ if cls is Provider or {'from_spec', '__init__'} & cls.__dict__.keys()
    )
    if defining is not Provider and 'from_spec' in defining.__dict__:
        return provider_class.from_spec
    return provider_class.__init__


def _provider_spec_factory(provider_class: type[Provider[Any]]) -> Callable[..., Provider[Any]]:
    """What creates a provider from its spec arguments: its `from_spec`, or else the class itself.

    The class itself is used when `from_spec` is an override it inherits while its own `__init__` takes the spec
    arguments.
    """
    if (
        _provider_spec_target(provider_class) is provider_class.__init__
        and provider_class.from_spec.__func__ is not Provider.from_spec.__func__
    ):
        return provider_class
    return provider_class.from_spec


def _is_secret_type(tp: Any) -> bool:
    return tp is SecretStr or SecretStr in get_args(tp)


def _has_json_schema(tp: Any) -> bool:
    try:
        TypeAdapter(tp).json_schema()
    except PydanticUserError:
        return False
    return True


def _provider_spec_params(target: Callable[..., Any]) -> dict[str, tuple[Any, bool]]:
    """The parameters of a provider's spec target that a spec can set, with their types and whether they're required.

    These are its secret parameters and those whose types have a JSON schema, which leaves out client objects.
    Positional-only parameters, like the Gateway's upstream provider, are left out too.
    """
    hints = get_function_type_hints(target)
    params: dict[str, tuple[Any, bool]] = {}
    for p in inspect.signature(target).parameters.values():
        if p.name == 'self' or p.kind in (p.POSITIONAL_ONLY, p.VAR_POSITIONAL, p.VAR_KEYWORD) or p.name not in hints:
            continue
        tp = hints[p.name]
        if _is_secret_type(tp) or _has_json_schema(tp):
            params[p.name] = (tp, p.default is p.empty)
    return params


def _provider_params_typed_dict(
    params: dict[str, tuple[Any, bool]], title: str, *, for_schema: bool
) -> tuple[Any, bool]:
    """A TypedDict of a provider's spec arguments, and whether any argument is required.

    For the JSON schema, secret arguments are typed as an `EnvVar` reference; otherwise they keep their type, to
    validate the `SecretStr` read from the environment variable.
    """
    fields: dict[str, Any] = {}
    for param, (tp, required) in params.items():
        if for_schema and _is_secret_type(tp):
            tp = EnvVar | None if type(None) in get_args(tp) else EnvVar
        fields[param] = tp if required else NotRequired[tp]
    td = TypedDict(title, fields)  # pyright: ignore[reportArgumentType]
    has_required = any(required for _, required in params.values())
    return with_config(ConfigDict(extra='forbid'))(td), has_required


def _build_provider_schema_types(custom_provider_types: Sequence[type[Provider[Any]]]) -> list[Any]:
    """Build the schema types for the custom and Gateway providers of a model spec, one per provider name.

    The built-in providers come from `_builtin_provider_schemas`, which reads the provider table instead of the classes.
    """
    from pydantic_ai.providers.gateway import UpstreamProvider

    schema_types: list[Any] = []
    for class_key, provider_class in _get_custom_provider_registry(custom_provider_types).items():
        schema_types.extend(
            _provider_schema_entries(
                [class_key], _provider_spec_target(provider_class), f'{provider_class.__name__}Spec'
            )
        )

    upstream_providers = [arg for literal in get_args(UpstreamProvider) for arg in get_args(literal)]
    gateway_names = [f'gateway/{upstream}' for upstream in upstream_providers]
    schema_types.extend(_provider_schema_entries(gateway_names, _gateway_provider_from_spec, 'GatewayProviderSpec'))
    return schema_types


def _builtin_provider_schemas(custom_class_keys: Collection[str], defs: dict[str, Any]) -> list[dict[str, Any]]:
    """The schemas of the built-in provider names, from the provider table, adding the definitions they use to `defs`.

    Only the providers whose packages are installed are listed, which is checked without importing them.
    """
    items: list[dict[str, Any]] = []
    for spec_provider in SPEC_PROVIDERS:
        if not all(_package_installed(package) for package in spec_provider.packages):
            continue
        ref = _add_spec_provider_arguments_def(spec_provider, defs)
        # A provider name always resolves to the built-in class, also when a custom class took over its class-style name.
        names = list(spec_provider.names)
        if spec_provider.class_key not in custom_class_keys:
            names.insert(0, spec_provider.class_key)
        for name in names:
            if not any(argument.required for argument in spec_provider.arguments):
                items.append({'const': name, 'type': 'string'})
            if ref is not None:
                items.append(
                    {
                        'additionalProperties': False,
                        'properties': {name: {'$ref': ref}},
                        'required': [name],
                        'type': 'object',
                    }
                )
    return items


def _add_spec_provider_arguments_def(spec_provider: SpecProvider, defs: dict[str, Any]) -> str | None:
    """Add the definition of a built-in provider's arguments to `defs`, and return its `$ref`, if it takes any.

    The definition has the form Pydantic gives the `TypedDict` of a custom provider's arguments.
    """
    if not spec_provider.arguments:
        return None
    title = f'{spec_provider.attribute}Spec'
    arguments_def: dict[str, Any] = {
        'additionalProperties': False,
        # Copied, so changing the schema doesn't change the table.
        'properties': {argument.name: deepcopy(argument.json_schema) for argument in spec_provider.arguments},
    }
    if required := [argument.name for argument in spec_provider.arguments if argument.required]:
        arguments_def['required'] = required
    arguments_def |= {'title': title, 'type': 'object'}
    # A custom provider class with the same class name has its definition under the title already.
    def_name = title if title not in defs else f'{spec_provider.module.replace(".", "__")}__{title}'
    defs[def_name] = arguments_def
    _add_spec_provider_defs(arguments_def, defs)
    return f'#/$defs/{def_name}'


def _add_spec_provider_defs(schema: Any, defs: dict[str, Any]) -> None:
    """Add the definitions from the provider table that a schema references, directly or through other ones, to `defs`."""
    if isinstance(schema, dict):
        schema = cast(dict[str, Any], schema)
        ref = schema.get('$ref')
        if isinstance(ref, str) and (name := ref.removeprefix('#/$defs/')) not in defs and name in SPEC_PROVIDER_DEFS:
            defs[name] = deepcopy(SPEC_PROVIDER_DEFS[name])
            _add_spec_provider_defs(defs[name], defs)
        for value in schema.values():
            _add_spec_provider_defs(value, defs)
    elif isinstance(schema, list):
        for item in cast(list[Any], schema):
            _add_spec_provider_defs(item, defs)


def _provider_schema_entries(names: Sequence[str], target: Callable[..., Any], title: str) -> list[Any]:
    """The schema types for provider names that resolve to the same class or function, sharing its arguments TypedDict."""
    params_td, has_required = _provider_params_typed_dict(_provider_spec_params(target), title, for_schema=True)
    entries: list[Any] = []
    for name in names:
        if not has_required:
            entries.append(Literal[name])
        if params_td.__annotations__:
            fields = {name: params_td}
            td = TypedDict(f'provider_spec_{name}', fields)  # pyright: ignore[reportArgumentType]
            entries.append(with_config(ConfigDict(extra='forbid'))(td))
    return entries
