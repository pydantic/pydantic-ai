import hashlib
import re
from collections.abc import Callable
from dataclasses import fields, is_dataclass
from typing import TYPE_CHECKING, Any, TypeGuard

from prefect.cache_policies import INPUTS, RUN_ID, TASK_SOURCE, CachePolicy
from prefect.context import TaskRunContext
from prefect.utilities.hashing import hash_objects
from prefect.utilities.importtools import to_qualified_name
from pydantic import BaseModel

from pydantic_ai import ToolsetTool
from pydantic_ai._egress import egress_fingerprint
from pydantic_ai._run_context import permission_layers
from pydantic_ai._utils import TOOL_CALL_ID_PREFIX
from pydantic_ai.durable_exec._workspace import WorkspaceCall
from pydantic_ai.messages import (
    AgentInstructionSource,
    BaseToolCallPart,
    BaseToolReturnPart,
    BinaryContent,
    CachePoint,
    CapabilityInstructionSource,
    CapabilityLoadDeltaPart,
    CapabilityPart,
    CapabilitySource,
    CompactionSurvival,
    FileUrl,
    InstructionDeltaPart,
    ModelRequestAttempt,
    ModelResponse,
    RunInstructionSource,
    TextContent,
    ToolAvailabilityDeltaPart,
    ToolReturnPart,
    ToolsetInstructionSource,
    UploadedFile,
    _CapabilityInstructionPart,  # pyright: ignore[reportPrivateUsage]
)
from pydantic_ai.models import ModelRequestParameters
from pydantic_ai.tools import RunContext, ToolDefinition
from pydantic_ai.usage import RequestUsage

from ._request_settings import dispatched_request_settings

if TYPE_CHECKING:
    from _typeshed import DataclassInstance

_NON_SERIALIZABLE = '<non-serializable>'
_BINARY_KEY = '__pydantic_ai_binary__'
_TYPE_KEY = f'{_BINARY_KEY}type'
"""Tags a content item's projection with its type.

Starts with `_BINARY_KEY`, so an ordinary dict's copy of it is escaped.
"""

_TYPE_TAGGED_ITEMS = (FileUrl, BinaryContent, UploadedFile, TextContent, CachePoint)
"""The content items whose projection carries `_TYPE_KEY`: file items, text items (`StructuredContent` included) and
cache points, any of which a task input can hold beside a plain dict with the same fields."""


class _ProjectedDict(dict[str, Any]):
    """Keep generated binary encodings and escaped keys unchanged across projection passes.

    Prefect serializes this as an ordinary JSON object; the type is only an in-memory marker.
    """


def _is_dict(obj: Any) -> TypeGuard[dict[str, Any]]:
    return isinstance(obj, dict)


def _is_list(obj: Any) -> TypeGuard[list[Any]]:
    return isinstance(obj, list)


def _is_tuple(obj: Any) -> TypeGuard[tuple[Any, ...]]:
    return isinstance(obj, tuple)


def _is_toolset_tool(obj: Any) -> TypeGuard[ToolsetTool]:
    return isinstance(obj, ToolsetTool)


def _is_tool_definition(obj: Any) -> TypeGuard[ToolDefinition]:
    return isinstance(obj, ToolDefinition)


def _is_run_context(obj: Any) -> TypeGuard[RunContext[object]]:
    return isinstance(obj, RunContext)


def _cacheable_value(value: Any) -> Any:
    """Project an arbitrary user-provided value for cache-key hashing, excluding non-serializable parts.

    Dependencies, run metadata and validation contexts routinely hold live resources (HTTP clients,
    DB connections, locks) that Prefect can't hash; those values are replaced with a stable sentinel
    rather than failing the task, while serializable siblings still fork the key. Plain non-dataclass
    and non-`BaseModel` objects are treated as indivisible values.
    """
    projected = _strip_cache_excluded_fields(value)
    # Expanding a model can expose bytes the first projection didn't reach. Keep any dataclasses
    # exposed alongside them intact, including their type and per-run fields, as the fallback did.
    return _hash_binary_values(_exclude_non_serializable(projected))


def _exclude_non_serializable(value: Any) -> Any:
    if hash_objects(value, raise_on_failure=False) is not None:
        return value
    if _is_dict(value):
        return _map_container(value, _exclude_non_serializable)
    if _is_list(value):
        return [_exclude_non_serializable(item) for item in value]
    if _is_tuple(value):
        return tuple(_exclude_non_serializable(item) for item in value)
    if isinstance(value, BaseModel):
        return {name: _exclude_non_serializable(getattr(value, name)) for name in type(value).model_fields}
    return _NON_SERIALIZABLE


def _replace_run_context(
    inputs: dict[str, Any],
) -> Any:
    """Replace RunContext objects with a dict containing only hashable fields.

    Recurses into the containers a task's bound parameters may nest them in: the durable base
    passes an operation's logical inputs as one `*args` tuple, so a `RunContext` is not always a
    top-level parameter. It still has to be projected there — hashing a raw `RunContext` fails
    outright (`Unable to create hash`) whenever `deps` holds something unserializable like a
    client, a pool, or a lock, which is exactly what `_cacheable_value` exists to absorb.
    """
    for key, value in inputs.items():
        if _is_container(value):
            inputs[key] = _map_container(value, lambda item: _replace_run_context({'_': item})['_'])
        elif _is_run_context(value):
            inputs[key] = _project_run_context(value)

    return inputs


def _project_run_context(value: RunContext[object]) -> dict[str, Any]:
    """The fields of a `RunContext` a task's work can depend on, each in a hashable form.

    This projection is hand-authored rather than derived from `fields(RunContext)`: most of what a
    `RunContext` holds is live run machinery that can't be hashed. Every field a task's work can
    depend on has to be listed here, because a tool task's only other inputs are the tool's name,
    its arguments and its `ToolDefinition` — there is no `messages`, `prompt` or `model_settings`
    input to carry them the way the model-request task's inputs do.
    `test_cache_key_run_context_projection_is_exhaustive` fails when a new field is neither
    projected here nor consciously categorized as cache-irrelevant.
    """
    return {
        'deps': _cacheable_value(value.deps),
        'agent': value.agent.name if value.agent is not None else None,
        'model': value.model.model_id,
        '_model_id': value.model_id,
        'retries': value.retries,
        # Keyed verbatim, unlike the framework-generated tool call IDs inside `messages`:
        # those are normalized so an identical history hashes the same across runs, but the
        # ID of the call being made is what separates two parallel calls to the same tool
        # with the same arguments, which must each execute rather than replay each other.
        'tool_call_id': value.tool_call_id,
        'tool_name': value.tool_name,
        # The run inputs a tool body can read. `metadata` and `validation_context` hold
        # arbitrary user values, so they get the same sentinel treatment as `deps`.
        'prompt': value.prompt,
        'metadata': _cacheable_value(value.metadata),
        'validation_context': _cacheable_value(value.validation_context),
        # Populated before every model request and still set while tools run, so two runs
        # that differ only in their settings must not share a tool result. Model-request
        # tasks additionally take it as a separate input.
        'model_settings': value.model_settings,
        # Tool keys are deliberately history-sensitive: a tool reading `ctx.messages` must
        # not replay a result produced against a different history. A flow retry replays a
        # value-identical history (`_strip_cache_excluded_fields` drops the per-run fields),
        # so this costs cross-run reuse of tool results, not retry idempotency.
        'messages': value.messages,
        'tool_call_approved': value.tool_call_approved,
        'tool_call_metadata': value.tool_call_metadata,
        'retry': value.retry,
        'max_retries': value.max_retries,
        'run_step': value.run_step,
        # Deferred-load state must be part of the key: two runs identical except for which
        # capabilities/tools have been loaded see different tools and must not share a cache
        # entry. Sorted for a deterministic key (sets have no stable iteration order).
        # `capability_active` is deliberately omitted (unlike Temporal's serializer, which
        # round-trips every field a hook might read): it's derived from `loaded_capability_ids`
        # plus the static capability set, so it adds no entropy the two fields above don't.
        'loaded_capability_ids': sorted(value.loaded_capability_ids),
        'discovered_tool_names': sorted(value.discovered_tool_names),
        # The dispatch-time widening of the two sets above, keyed for the same reason and by
        # the same rule: a tool reading `is_tool_available` sees a different answer when it
        # differs, so two runs that differ only here must not share an entry.
        '_anchored_evidence': (
            sorted(value._anchored_evidence.discovered_tool_names),  # pyright: ignore[reportPrivateUsage]
            sorted(value._anchored_evidence.loaded_capability_ids),  # pyright: ignore[reportPrivateUsage]
        ),
        # A tool or capability may read `usage_limits` to fork its behavior (e.g. budget
        # disclosure), so two runs identical except for their limits must not share a cache
        # entry. `_strip_cache_excluded_fields` recurses into the `UsageLimits` dataclass to
        # hash it by value; `None` (bare/synthetic context) hashes distinctly.
        'usage_limits': value.usage_limits,
        **({'workspace': value.workspace.ref} if value.workspace.ref is not None else {}),
        # A dynamic toolset's discovery, validation and call tasks list it again under this
        # path and read retry counts by the names it gives the tools, so one toolset listed
        # under two prefixes must not share a cache entry. Projected only when set, so other
        # keys are unchanged.
        **(
            {'_tool_name_path': tool_name_path}
            if (tool_name_path := value._tool_name_path)  # pyright: ignore[reportPrivateUsage]
            else {}
        ),
        # A tool reading `deadline` or `remaining_time()` must not replay a result computed under
        # a different time budget. A flow retry records the run's start time, so a retried run with
        # the same `timeout=` has the same deadline and still hits. Projected only when set, so the
        # keys of runs without a deadline are unchanged.
        **({'deadline': value.deadline} if value.deadline is not None else {}),
        # A tool reads `tool_access='copy'` capability state from a copy of these values, and its recorded result
        # carries its change against them, so a task that started from other values must not replay it. The values list
        # each set's items sorted, so a retry on a worker that iterates a set in another order still hits. Projected
        # only when there are any, so other keys are unchanged.
        **(
            {'_capability_state': capability_state}
            if (run_state := value._run_state) is not None  # pyright: ignore[reportPrivateUsage]
            and (capability_state := run_state.snapshot())
            else {}
        ),
        # A tool reading `user_id` must not replay a result computed for another user. Projected only
        # when set, so the keys of runs without one are unchanged.
        **({'user_id': value.user_id} if value.user_id is not None else {}),
        # A fetch routed through one egress proxy must not replay a result fetched through another. The fingerprint
        # carries no credential. Projected only when a proxy is set, so the keys of runs without one are unchanged.
        **({'network': egress_fingerprint(value.network.proxy)} if value.network.proxy is not None else {}),
        # A delegation run under a different managed permission layer can end differently, so it must not replay
        # another's result. Projected only when set, so the keys of runs without one are unchanged.
        **({'_permission_layers': layers} if (layers := permission_layers(value)) is not None else {}),
        # A durable `process_history` reads the parameters of the request it processes the history for (its tools,
        # output schema, instructions), so two requests that differ only in them must not replay each other's
        # processed history. Hashed like a model-request task's own parameters, with their sets sorted for a
        # deterministic key. Projected only when set, which is only while `process_history` runs, so the keys of
        # tool and other tasks are unchanged.
        **(
            {'model_request_parameters': _sorted_sets(_strip_cache_excluded_fields(params))}
            if (params := value.model_request_parameters) is not None
            else {}
        ),
    }


def _sorted_sets(value: Any) -> Any:
    """`value` with every set in it replaced by a sorted list, as sets have no stable iteration order."""
    if isinstance(value, set | frozenset):
        return sorted(value, key=repr)  # pyright: ignore[reportUnknownArgumentType,reportUnknownVariableType]
    if _is_container(value):
        return _map_container(value, _sorted_sets)
    return value


_CACHE_EXCLUDED_FIELDS = frozenset({'timestamp', 'run_id', 'conversation_id'})
"""Message dataclass fields excluded from cache key computation as they vary per-run."""

_CAPABILITY_PART_EXCLUDED_FIELDS = frozenset({'timestamp', 'record_id', 'origin_run_id'})
"""A [`CapabilityPart`][pydantic_ai.messages.CapabilityPart]'s per-record fields, which never reach the model.

Excluded on every kind, which is usually defined outside `pydantic_ai`; the kind's own fields stay in the key.
"""

_MODEL_RESPONSE_EXCLUDED_FIELDS = frozenset({'request_timestamp', 'duration'})
"""A [`ModelResponse`][pydantic_ai.messages.ModelResponse]'s request timing, which varies per run like its `timestamp`."""

_MODEL_REQUEST_ATTEMPT_EXCLUDED_FIELDS = frozenset({'duration'})
"""A [`ModelRequestAttempt`][pydantic_ai.messages.ModelRequestAttempt]'s timing, measured again when a retried flow repeats it."""

_INSTRUCTION_SOURCE_EXCLUDED_FIELDS = frozenset({'kind'})
"""An instruction source's type tag, left out so the keys of instruction ids stay what they were before it was added."""

_INSTRUCTION_SOURCE_TYPES = (
    AgentInstructionSource,
    ToolsetInstructionSource,
    CapabilityInstructionSource,
    RunInstructionSource,
)

_OPERATOR_SOURCE_EXCLUDED_FIELDS = frozenset({'source'})
"""An instruction change's `source` at its default, the operator's, left out so the keys of operator changes hold."""

_SYNTHETIC_CAPABILITY_ID = re.compile(r'<[a-z0-9_]+:[0-9a-f]{6}>')
"""The key a run gives a capability with no `id`, which differs every run (`_synthetic_capability_id`)."""


def _is_framework_class(cls: type) -> bool:
    module = cls.__module__
    return module == 'pydantic_ai' or module.startswith('pydantic_ai.')


_MESSAGES_MODULE = 'pydantic_ai.messages'
"""The module of the message and part classes whose per-run fields stay out of keys."""


def _message_field_names(cls: 'type[DataclassInstance]') -> frozenset[str]:
    """The dataclass fields of `cls` that a message or part class in `pydantic_ai.messages` introduces.

    All of them for a class defined there. For a class defined elsewhere, those it inherits unchanged from one,
    like the `timestamp` of a tool part subclassed with `kind=`, but not the fields it adds or redeclares itself: a
    dataclass reuses the field objects it inherits, so a redeclared one is a different object. Only messages vary
    these fields per run: another `pydantic_ai` class, such as a `Conversation` passed as `deps`, or a subclass of
    one, keeps its identifiers in the key, since a tool may load data by them.
    """
    if cls.__module__ == _MESSAGES_MODULE:
        return frozenset(f.name for f in fields(cls))
    cls_fields = fields(cls)
    message_names: set[str] = set()
    for base in cls.__mro__:
        if base.__module__ == _MESSAGES_MODULE:
            base_fields = base.__dict__.get('__dataclass_fields__', {})
            message_names.update(f.name for f in cls_fields if base_fields.get(f.name) is f)
    return frozenset(message_names)


def _normalized_field_value(obj: object, name: str, value: Any, *, is_framework: bool) -> Any:
    """`value` in the form it is keyed by.

    A per-run framework id becomes a fixed stand-in, and a value a JSON round-trip changes becomes the form both
    sides share.
    """
    if name == 'audio_seconds' and isinstance(obj, RequestUsage) and isinstance(value, float) and value.is_integer():
        # `RequestUsage.audio_seconds` defaults to the integer `0`, so a JSON round-trip reloads it as `0.0`,
        # and Prefect keys `0` and `0.0` apart. Both spell the same value, so they key the same.
        return int(value)
    if name == '_media_type' and isinstance(obj, FileUrl | UploadedFile):
        # A message loaded from JSON fills this private field from the public `media_type` alias, which an
        # in-memory instance leaves unset. The public computed value is the same either way and still tells
        # different media types apart.
        try:
            return obj.media_type
        except ValueError:
            return None
    if name == '_identifier' and isinstance(obj, FileUrl | UploadedFile):
        # Same for `identifier`: a loaded message stores in the private field the value the public property
        # computes for an in-memory instance.
        return obj.identifier
    if not isinstance(value, str):
        return value
    if is_framework and name == 'tool_call_id' and value.startswith(TOOL_CALL_ID_PREFIX):
        return '<framework-generated>'
    if (
        name == 'capability_id'
        and isinstance(obj, CapabilityPart | CapabilitySource | ToolDefinition)
        and _SYNTHETIC_CAPABILITY_ID.fullmatch(value)
    ):
        # Stamped on a capability part, its source, or a tool it contributes by a capability with no `id`: it never
        # reaches the model, and only tells that run's capabilities apart.
        return '<unnamed-capability>'
    return value


def _unset_delta_fields(obj: CapabilityLoadDeltaPart | ToolAvailabilityDeltaPart) -> set[str]:
    """The fields of a load or reveal left out of its key while empty or unset, so a key stays what it was before they were added."""
    if isinstance(obj, CapabilityLoadDeltaPart):
        return {
            name
            for name, unset in (
                ('unloaded', not obj.unloaded),
                ('reloadable', obj.reloadable is None),
                ('_prepared_tools', obj._prepared_tools is None),  # pyright: ignore[reportPrivateUsage]
            )
            if unset
        }
    return {
        name
        for name, unset in (
            ('tools_removed', not obj.tools_removed),
            ('_private_tools', not obj._private_tools),  # pyright: ignore[reportPrivateUsage]
        )
        if unset
    }


def _excluded_fields(obj: object, *, message_fields: frozenset[str]) -> frozenset[str]:
    """The fields of dataclass `obj` left out of its key."""
    excluded_fields = _CACHE_EXCLUDED_FIELDS & message_fields
    if isinstance(obj, CapabilityPart):
        excluded_fields |= _CAPABILITY_PART_EXCLUDED_FIELDS
    elif isinstance(obj, ModelResponse):
        excluded_fields |= _MODEL_RESPONSE_EXCLUDED_FIELDS
    elif isinstance(obj, ModelRequestAttempt):
        excluded_fields |= _MODEL_REQUEST_ATTEMPT_EXCLUDED_FIELDS
    elif isinstance(obj, _INSTRUCTION_SOURCE_TYPES):
        excluded_fields |= _INSTRUCTION_SOURCE_EXCLUDED_FIELDS
    elif isinstance(obj, InstructionDeltaPart) and obj.authority == 'operator':
        # A lowered source changes how the block is rendered, so it stays in the key.
        excluded_fields |= _OPERATOR_SOURCE_EXCLUDED_FIELDS
    elif isinstance(obj, ModelRequestParameters):
        # Derived from `deferred_capability_ids`, which stays in the key: a run that gains a deferred capability still
        # forks it. Left out so the keys of runs that already had one stay what they were before the field was added.
        excluded_fields |= {'may_add_deferred_tools'}
    return excluded_fields | _unset_newer_fields(obj)


def _unset_newer_fields(obj: object) -> frozenset[str]:
    """Fields added after keys were first computed, left out while unset so keys stay what they were before them.

    One independent check per field: an object can have several of them unset at once.
    """
    unset: set[str] = set()
    if isinstance(obj, ToolDefinition | BaseToolCallPart | BaseToolReturnPart) and obj.ui_visibility is None:
        # A set stamp stays in the key, since the model task's cached response carries it.
        unset.add('ui_visibility')
    if isinstance(obj, ModelRequestParameters) and not obj._unforced_tool_choice:  # pyright: ignore[reportPrivateUsage]
        # A run that unforced the tool choice sends a different request.
        unset.add('_unforced_tool_choice')
    if isinstance(obj, CapabilityLoadDeltaPart | ToolAvailabilityDeltaPart):
        unset |= _unset_delta_fields(obj)
    if isinstance(obj, WorkspaceCall) and not obj.destination:
        # Only `move` and `copy` set it.
        unset.add('destination')
    if isinstance(obj, ModelResponse) and obj.pricing_provider is None:
        unset.add('pricing_provider')
    if isinstance(obj, ToolDefinition):
        unset |= _unset_newer_tool_definition_fields(obj)
    if isinstance(obj, ToolReturnPart) and obj.answered_by is None:
        unset.add('answered_by')
    if isinstance(obj, CapabilityPart | CompactionSurvival):
        unset |= _unset_compaction_survival_fields(obj)
    if isinstance(obj, _CapabilityInstructionPart):
        unset |= _unset_lowered_system_prompt_fields(obj)
    return frozenset(unset)


def _unset_compaction_survival_fields(obj: CapabilityPart | CompactionSurvival) -> set[str]:
    """The fields of `_unset_newer_fields` that compaction survival added, to a capability part and to its policy."""
    if isinstance(obj, CapabilityPart):
        # A set policy stays in the key: it decides which parts later requests carry after a compaction.
        return {'compaction_survival'} if obj.compaction_survival is None else set()
    if obj.lifetime == 'conversation':
        # A part kept only for its run stays in the key: a later run's requests leave it out.
        return {'lifetime'}
    return set()


def _unset_lowered_system_prompt_fields(part: _CapabilityInstructionPart) -> set[str]:
    """The fields of `_unset_newer_fields` that only a lowered system prompt has.

    Set, each stays in the key: `ReinjectSystemPrompt` replaces a part with a `dynamic_ref` and removes a forwarded one,
    so either changes what later requests send.
    """
    unset: set[str] = set()
    if part.dynamic_ref is None:
        unset.add('dynamic_ref')
    if not part.forwarded:
        unset.add('forwarded')
    return unset


def _unset_newer_tool_definition_fields(tool: ToolDefinition) -> set[str]:
    """The fields of `_unset_newer_fields` that only a tool definition has."""
    unset: set[str] = set()
    if tool.annotations is None:
        unset.add('annotations')
    if tool.description_authority == 'operator':
        # A lowered one stays in the key.
        unset.add('description_authority')
    return unset


def _strip_cache_excluded_fields(
    obj: Any | dict[str, Any] | list[Any] | tuple[Any, ...],
) -> Any:
    """Recursively convert dataclasses to dicts, excluding cache-irrelevant fields.

    Only fields a message or part class (`pydantic_ai.messages`) introduces are excluded, including those a class
    defined elsewhere inherits from one. Fields of other dataclasses, framework or user-provided, and plain dict
    keys are meaningful input data and must fork the key even when they share a name with a per-run message field.
    """
    if is_dataclass(obj) and not isinstance(obj, type):
        return _strip_dataclass_fields(obj)
    elif _is_dict(obj):
        return _map_container(obj, _strip_cache_excluded_fields)
    elif _is_list(obj):
        return [_strip_cache_excluded_fields(item) for item in obj]
    elif _is_tuple(obj):
        return tuple(_strip_cache_excluded_fields(item) for item in obj)
    return _hash_binary_values(obj)


def _strip_dataclass_fields(obj: 'DataclassInstance') -> dict[str, Any]:
    """A dataclass instance's fields, each stripped, without those a message class varies per run."""
    result: dict[str, Any] = {}
    is_framework = _is_framework_class(type(obj))
    excluded_fields = _excluded_fields(obj, message_fields=_message_field_names(type(obj)))
    for f in fields(obj):
        if f.name not in excluded_fields:
            value = _normalized_field_value(obj, f.name, getattr(obj, f.name), is_framework=is_framework)
            result[f.name] = _strip_cache_excluded_fields(value)
    projected = _project_dict(result, lambda item: item)
    if isinstance(obj, _TYPE_TAGGED_ITEMS):
        # Otherwise a dict with the same fields would share the item's key and could replay its result.
        return _ProjectedDict({_TYPE_KEY: to_qualified_name(type(obj)), **projected})
    return projected


def _hash_binary_values(obj: Any) -> Any:
    """Normalize binary values in plain containers without expanding models or dataclasses."""
    if _is_container(obj):
        return _map_container(obj, _hash_binary_values)
    if isinstance(obj, bytes | bytearray):
        try:
            obj.decode()
        except UnicodeDecodeError:
            # Prefect's JSON encoder decodes these as UTF-8, so binary content like an image pushes
            # `hash_objects` onto its `cloudpickle` fallback, where the key depends on which objects
            # the payload shares as well as on their values (see `_replace_toolset_tools`). A digest
            # stays on the JSON path. Ordinary dict keys in this namespace are escaped below,
            # so a caller-supplied descriptor cannot replay a binary input's result.
            return _ProjectedDict(
                {_BINARY_KEY: {'__class__': to_qualified_name(type(obj)), 'sha256': hashlib.sha256(obj).hexdigest()}}
            )
    return obj


def _is_container(obj: Any) -> bool:
    return _is_list(obj) or _is_tuple(obj) or _is_dict(obj)


def _map_container(container: Any, project: Callable[[Any], Any]) -> Any:
    """Project container items and escape reserved dictionary keys once."""
    if _is_dict(container):
        return _project_dict(container, project)
    if _is_tuple(container):
        return tuple(project(item) for item in container)
    return [project(item) for item in container]


def _project_dict(container: dict[str, Any], project: Callable[[Any], Any]) -> dict[str, Any]:
    result = {key: project(item) for key, item in container.items()}
    if isinstance(container, _ProjectedDict):
        return _ProjectedDict(result)
    if any(isinstance(key, str) and key.startswith(_BINARY_KEY) for key in result):
        # Escape the whole prefix, including already-prefixed caller keys, to avoid moving
        # the collision to another ordinary dict. The marker prevents escaping twice.
        return _ProjectedDict(
            {
                _BINARY_KEY + key if isinstance(key, str) and key.startswith(_BINARY_KEY) else key: item
                for key, item in result.items()
            }
        )
    return result


def _replace_toolset_tools(
    inputs: dict[str, Any],
) -> Any:
    """Replace `ToolsetTool` objects with their JSON-native toolset ID and `ToolDefinition`.

    A `ToolsetTool` carries live objects — the toolset that produced it, the function to call, and
    an `args_validator` Prefect's JSON serializer can't handle — which pushes `hash_objects` onto
    its `cloudpickle` fallback. There the digest depends on which objects the payload *shares*
    (pickle emits memo references for repeats) rather than on their values, so the key changes
    between the first attempt, where the tool name and the tool definition's name are the same
    string object, and a flow retry, where the model response was replayed from its own cache and
    deserialized into fresh objects. That made tool results never replay, re-running non-idempotent
    tools on every retry.

    The toolset's ID and the `ToolDefinition` together are the tool's value identity, and both hash
    over the JSON path, so the key is value-addressed and stable across attempts. The ID is what
    distinguishes two toolsets that expose an identically defined tool: every toolset's tool task is
    the same function, so `TASK_SOURCE` doesn't tell them apart, and a tool's name is only unique
    within its own toolset.

    Recurses into containers for the same reason as [`_replace_run_context`][]: the durable base
    passes an operation's logical inputs as one `*args` tuple, so a `ToolsetTool` is not always a
    top-level parameter.

    A dynamic toolset's tool call carries a bare `ToolDefinition` instead of a `ToolsetTool`
    (`_DynamicCallToolCacheIdentity` projects `params.tool_def`), so those are projected too. Their
    `metadata` is where per-tool config lives and may hold a live resource, which `hash_objects`
    cannot serialize at all -- without the sentinel `compute_key` raises rather than degrading.
    """

    def project(value: Any) -> Any:
        if _is_container(value):
            return _map_container(value, project)
        if _is_toolset_tool(value):
            # Keyed by the `id` chosen for the toolset, so a hostname-derived one leaves keys as they were.
            return {'toolset': value.toolset._explicit_id, 'tool_def': _cacheable_value(value.tool_def)}  # pyright: ignore[reportPrivateUsage]
        if _is_tool_definition(value):
            return _cacheable_value(value)
        return value

    return {key: project(value) for key, value in inputs.items()}


class PrefectAgentInputs(CachePolicy):
    """Cache policy designed to handle input hashing for PrefectAgent cache keys.

    Computes a cache key based on inputs, ignoring per-run fields like 'timestamp' and 'run_id',
    and serializing RunContext objects to only include hashable fields.
    """

    def compute_key(
        self,
        task_ctx: TaskRunContext,
        inputs: dict[str, Any],
        flow_parameters: dict[str, Any],
        **kwargs: Any,
    ) -> str | None:
        """Compute cache key from inputs with per-run fields removed and RunContext serialized."""
        if not inputs:
            return None

        inputs_without_toolset_tools = _replace_toolset_tools(inputs)
        inputs_with_hashable_context = _replace_run_context(inputs_without_toolset_tools)
        filtered_inputs = _strip_cache_excluded_fields(inputs_with_hashable_context)
        if (dispatched := dispatched_request_settings()) is not None and dispatched.digest is not None:
            # A model request whose capabilities added settings with `resolve_model_settings`, like a tenant's
            # credential, must not share a cache entry with one that got different ones: the inputs alone can be
            # the same for two tenants' nested runs in one flow. Only the digest is keyed, and only when there are
            # settings, so the keys of requests without them are what they were before.
            filtered_inputs = {**filtered_inputs, '_resolved_settings_digest': dispatched.digest}

        return INPUTS.compute_key(task_ctx, filtered_inputs, flow_parameters, **kwargs)


DEFAULT_PYDANTIC_AI_CACHE_POLICY = PrefectAgentInputs() + TASK_SOURCE + RUN_ID
