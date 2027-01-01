from __future__ import annotations

from collections.abc import Mapping
from datetime import datetime
from typing import TYPE_CHECKING, Any, overload

from opentelemetry.trace import NoOpTracer
from pydantic import TypeAdapter
from typing_extensions import TypeVar

from pydantic_ai import messages as _messages
from pydantic_ai._deferred_capabilities import CodeUnloadedCache, context_code_unloaded_capability_ids
from pydantic_ai._egress import egress_fingerprint
from pydantic_ai._enqueue import EnqueueGuard
from pydantic_ai._mcp_apps import app_resource_uri
from pydantic_ai._run_context import (
    AnchoredEvidence,
    CapabilityEventT,
    CustomEventT,
    ToolNamePath,
    _PermissionLayers,  # pyright: ignore[reportPrivateUsage]
    permission_layers,
)
from pydantic_ai._usage_reservations import reserved_usage_limits
from pydantic_ai.capabilities.abstract import select_workspace
from pydantic_ai.exceptions import UserError
from pydantic_ai.messages import CapabilityEvent, CustomEvent, ToolKindLike
from pydantic_ai.network import Network
from pydantic_ai.tools import RunContext, SpanReference, ToolDefinition
from pydantic_ai.usage import RunUsage, UsageLimits
from pydantic_ai.workspaces import Workspace, WorkspaceRef
from pydantic_ai.workspaces.unavailable import NO_WORKSPACE, UnavailableWorkspace

from ._toolset import (
    CompactionRequestGuard,
    DispatchSnapshots,
    UnitCapabilityState,
    compaction_request_not_supported_message,
    validation_context_from_agent,
)
from ._utils import agent_instrumentation_settings

if TYPE_CHECKING:
    from pydantic_ai.agent.abstract import AbstractAgent

    from ._spec import DurabilityEngineSpec

__all__ = ('DurableRunContext',)

AgentDepsT = TypeVar('AgentDepsT', default=object, covariant=True)
"""Type variable for the agent dependencies in `RunContext`."""


# The serialized run context crosses the durable unit boundary as an untyped mapping (`Any`, so
# subclasses can add their own fields), which means a value whose type isn't JSON-native arrives
# back in a different shape than it went in: a model or content object as a plain dict, a set as a
# list. Every carried field with such a type is listed here with the shape it arrives in and the
# adapter that turns it back into the real thing, so unit-side code gets the objects it would get
# in a non-durable run: `usage`/`usage_limits` drive the mid-chain continuation usage check, while
# the history-derived sets and dispatch-only supplements feed tool availability. Unit-side
# mutations are discarded; reveal deltas are applied to container state after the unit returns.
_str_set_ta: TypeAdapter[set[str]] = TypeAdapter(set[str])
_REHYDRATORS: tuple[tuple[str, type[Any], TypeAdapter[Any]], ...] = (
    ('usage', dict, TypeAdapter(RunUsage)),
    ('usage_limits', dict, TypeAdapter(UsageLimits)),
    ('deadline', str, TypeAdapter(datetime)),
    ('loaded_capability_ids', list, _str_set_ta),
    ('discovered_tool_names', list, _str_set_ta),
    ('available_tool_names', list, _str_set_ta),
    ('active_capability_ids', list, _str_set_ta),
    ('_deferred_capability_ids', list, _str_set_ta),
    ('_anchored_evidence', dict, TypeAdapter(AnchoredEvidence)),
    ('_tool_name_path', list, TypeAdapter(ToolNamePath)),
    ('_run_span', dict, TypeAdapter(SpanReference)),
    ('_tool_call_span', dict, TypeAdapter(SpanReference)),
    # Not a `RunContext` field: the ref rides alongside so the unit can rebuild `workspace`.
    ('workspace_ref', dict, TypeAdapter(WorkspaceRef)),
)

# Fields that `serialize_run_context` doesn't carry but that are still readable inside a unit, as
# `None` unless the framework attaches something: `agent` and `root_capability` are re-attached
# from the worker's agent instance by `restore`, `pending_messages` is replaced by an `EnqueueGuard`
# so `ctx.enqueue()` raises an explanation, `_compaction_requests` by a `CompactionRequestGuard` so
# `ctx.request_compaction()` does too, and `tool_manager` is documented to be `None` inside a
# unit — `available_tool_names` then reads the snapshot serialized at dispatch time (see the
# property override below), or falls back to `discovered_tool_names` without one.
# `realtime_session` is a live session object that cannot cross the boundary, and its contract
# already makes `None` mean "not available here". `_run_held_toolsets` is the same: a unit may run
# in another process, so it enters its own toolset instead of reusing the one the run holds.
# `_dispatched_tool_name` names a tool in `tool_manager`, so it has nothing to name inside a unit, and
# `_dispatched_capability` is the live capability that owned it, which a unit doesn't carry either.
# `_answered_by` is read only by the `Instrumentation` capability's workflow-side `wrap_tool_execute` span, and
# `_tool_call` only by the engine where the call is dispatched, as `args_as_sent`. `_run_error` is set only on the
# context `on_deactivate` gets when the run ends, which runs in workflow code, never inside a unit.
_NONE_UNLESS_ATTACHED = (
    'agent',
    'root_capability',
    'pending_messages',
    '_compaction_requests',
    'tool_manager',
    'realtime_session',
    '_durable_operations',
    '_run_capabilities_by_id',
    '_run_held_toolsets',
    '_dispatched_tool_name',
    '_dispatched_capability',
    '_answered_by',
    '_tool_call',
    '_run_error',
)

# Reading any other omitted field raises instead of returning the `RunContext` dataclass default,
# which would silently pass for real run state (e.g. `instrumentation_version` reading as the
# default version rather than the run's, or `prompt` as `None` for a subclass that drops it).
_GUARDED_FIELDS = frozenset(RunContext.__dataclass_fields__) - {'deps', *_NONE_UNLESS_ATTACHED}

# Defaulted rather than guarded when a payload doesn't carry it. Unlike the guarded fields, the
# dataclass default can't be mistaken for real run state here: empty means "no anchored evidence",
# which is exactly what `is_tool_available` reads when the serving response has no provenance. A
# custom `serialize_run_context` written before this field existed therefore keeps answering — with
# the history-derived window — instead of raising for a field it never knew to carry.
# `deadline` is defaulted for the same reason: a unit dispatched by a worker that predates it, or a
# custom `serialize_run_context` that doesn't carry it, sees no deadline, so an agent its tool runs
# just doesn't inherit one, rather than the tool failing on the read.
# `_tool_name_path` is serialized only when a name-changing wrapper set it, and empty is what a
# listing outside one carries: a payload without it lists like a run without wrappers did.
# `user_id` is likewise serialized only when set, and `None` is what a run without one carries.
# `trace_include_content` is defaulted to `False` so a payload without it records no content and a
# capability that reads it doesn't raise.
# `_permission_layers` is carried only when the harness set a managed layer for the call, so other payloads are
# unchanged; `__init__` wraps what arrives, `None` included, in a fresh holder.
# `_run_span` and `_tool_call_span` are carried only in a traced run, and `None` is what an untraced run
# has: a payload without them, also from a worker that predates them, opens its spans as before.
# `_enclosing_runs` holds live contexts and is never carried: a run started inside a unit is started in the
# unit's context, and the unit's own requests are asked about by the run's capabilities alone.
_DEFAULTED_UNLESS_CARRIED: tuple[tuple[str, Any], ...] = (
    ('_enclosing_runs', ()),
    ('_run_start_unit_depth', None),
    ('_anchored_evidence', AnchoredEvidence()),
    ('deadline', None),
    ('_tool_name_path', ()),
    ('user_id', None),
    ('trace_include_content', False),
    ('_run_span', None),
    ('_tool_call_span', None),
    ('_tool_refusal', None),
    ('_permission_layers', None),
)

# Payloads written by a worker running an older version, or by a custom `serialize_run_context` that
# still spells the old name. A unit can be dispatched by one worker version and replayed by another,
# so the old key has to keep arriving at the renamed field — otherwise the field lands in `__dict__`
# under a name nothing reads, and `capability_active` raises as "not carried".
_RENAMED_FIELDS: tuple[tuple[str, str], ...] = (
    ('capability_loaded', 'capability_active'),
    ('available_capability_ids', 'active_capability_ids'),
)


class DurableRunContext(RunContext[AgentDepsT]):
    """A [`RunContext`][pydantic_ai.tools.RunContext] rebuilt inside a durable unit that runs outside the run's process.

    Engines whose durable units (activities, tasks) can run on another worker serialize the run
    context at dispatch with [`serialize_run_context`][pydantic_ai.durable_exec.DurableRunContext.serialize_run_context]
    and rebuild it worker-side with [`restore`][pydantic_ai.durable_exec.DurableRunContext.restore].

    By default, only the `deps`, `run_id`, `conversation_id`, `user_id`, `metadata`, `retries`, `tool_call_id`, `tool_name`,
    `tool_call_approved`, `tool_call_metadata`, `retry`, `max_retries`, `run_step`, `usage`, `usage_limits`,
    `deadline`, `partial_output`, `trace_include_content`, `instrumentation_version`, `loaded_capability_ids`,
    `discovered_tool_names`, the private dispatch-only availability supplements, and `capability_active`
    attributes are carried, plus, for a tool call, the id of the capability its tool belongs to (so
    [`attributed_to`][pydantic_ai.tools.RunContext.attributed_to] refuses a capability's tool as it does in-process),
    and for a tool with an MCP Apps UI, the model's call arguments. Reading any other field raises a `UserError` rather than returning its default
    value, so a field that didn't cross the boundary can't be mistaken for real run state.

    `agent` and `root_capability` are re-attached from the worker's agent instance, `pending_messages`
    holds a guard that makes [`enqueue`][pydantic_ai.tools.RunContext.enqueue] raise, and `tool_manager`
    and `realtime_session` are `None`: they hold live run state that isn't serializable. Tool availability
    (`available_tool_names`, `active_capability_ids`, [`tool_name_for_kind`][pydantic_ai.tools.RunContext.tool_name_for_kind])
    answers from snapshots taken at dispatch time. A live `workspace` cannot cross the boundary either:
    only its [`WorkspaceRef`][pydantic_ai.workspaces.WorkspaceRef] is serialized, and `restore` rebuilds
    `workspace` from it through the agent's capabilities. `validation_context` isn't serialized, because it's an
    arbitrary user object; it's rebuilt from the agent's `validation_context` setting the first time
    it's read.

    Engines subclass this to word errors for their own runtime. Users of an engine subclass that to carry
    more fields: override `serialize_run_context` to add keys to the mapping, which reach `__init__` as
    keyword arguments and become readable attributes.
    """

    def __init__(self, deps: AgentDepsT, **kwargs: Any):
        kwargs.setdefault('workspace', Workspace(NO_WORKSPACE))
        self.__dict__ = {**kwargs, 'deps': deps}
        for old_name, new_name in _RENAMED_FIELDS:
            # Keyed on presence, not truthiness: `capability_active` is `None` for every unit
            # dispatched outside capability dispatch — the common case — and a value-based guard
            # would drop the key there, leaving the renamed field absent and the guard below
            # reporting it as one that never crossed the boundary.
            if old_name in self.__dict__:
                self.__dict__.setdefault(new_name, self.__dict__.pop(old_name))
        for name in _NONE_UNLESS_ATTACHED:
            self.__dict__.setdefault(name, None)
        for name, default in _DEFAULTED_UNLESS_CARRIED:
            self.__dict__.setdefault(name, default)
        # A memo of what `messages` records, not run state: each context gets its own. The unit doesn't get `messages`,
        # so what it records of unloads from code arrives as a snapshot, carried only when there are any. Without one,
        # a context that carries `messages` reads them as in-process, and any other has none to read.
        carried: dict[str, bool] | None = self.__dict__.pop('_code_unloaded_capability_ids', None)
        if carried is None and 'messages' not in self.__dict__:
            carried = {}
        self.__dict__['_code_unloaded_cache'] = CodeUnloadedCache(carried=carried)
        for name, wire_type, adapter in _REHYDRATORS:
            if isinstance(value := self.__dict__.get(name), wire_type):
                self.__dict__[name] = adapter.validate_python(value)
        if not isinstance(layers := self.__dict__['_permission_layers'], _PermissionLayers):
            self.__dict__['_permission_layers'] = _PermissionLayers(layers)
        # `dataclasses.replace` rebuilds a context from its instance fields, so only the carried
        # fields (plus the dispatch snapshots) are listed: a copy made inside the unit keeps them.
        setattr(
            self,
            '__dataclass_fields__',
            {
                name: field
                for name, field in (RunContext.__dataclass_fields__ | DispatchSnapshots.__dataclass_fields__).items()
                if name in self.__dict__
            },
        )

    def _tool_owner_unresolved(self) -> bool:
        # The unit has no tool manager to read its tool's capability from, only the owner carried for a tool call's
        # unit. Without one (an older payload, a custom serializer, a unit that isn't for a tool), `attributed_to`
        # fails closed.
        return '_tool_capability_id' not in self.__dict__

    def _enqueue_attribution(self) -> tuple[str | None, _messages.Authority]:
        # The unit names who's enqueuing only by what it carries: the capability its durable operation runs as, or
        # the tool's capability. Without either, it can't tell a capability's code from the application's, so it
        # refuses rather than taking what it enqueues as the application's.
        if self._own_capability() is None and '_tool_capability_id' not in self.__dict__:
            raise UserError(
                'Enqueuing here is not supported: this durable unit was dispatched without the capability or tool '
                "it runs for, so what it enqueues can't be attributed. Enqueue from a capability hook, a capability "
                'durable operation or a tool instead.'
            )
        return super()._enqueue_attribution()

    def _dispatched_tool_capability_id(self) -> str | None:
        # Keyed on presence, not value: `None` names an application tool, which may attribute its context.
        return self.__dict__.get('_tool_capability_id')

    def __getattribute__(self, name: str) -> Any:
        if name in _GUARDED_FIELDS and name not in object.__getattribute__(self, '__dataclass_fields__'):
            if name == 'validation_context' and (agent := object.__getattribute__(self, '__dict__').get('agent')):
                # Not carried, because it's an arbitrary user object: rebuilt on first read from the
                # agent's `validation_context` setting, so a resolver that reads a field this context
                # doesn't carry fails only where it's actually used. Without an agent there is no
                # setting to rebuild from, so it stays guarded like any other uncarried field.
                value = validation_context_from_agent(agent)(self)
                self.__dict__['validation_context'] = value
                # A shallow copy shares the instance field map: give this context its own before
                # exposing the field, so a copy it was made from (or that was made from it) keeps
                # rebuilding its own value instead of reading the class default.
                self.__dict__['__dataclass_fields__'] = dict(object.__getattribute__(self, '__dataclass_fields__'))
                self._expose_field('validation_context')
                return value
            raise UserError(self.unavailable_field_message(name))
        return super().__getattribute__(name)

    def unavailable_field_message(self, name: str) -> str:
        """The error raised when user code reads a field that didn't cross the boundary.

        Engines override this to name their durable unit and how to carry more fields.
        """
        return (
            f'{name!r} is not available on {self.__class__.__name__!r} inside a durable unit. '
            f'To make the attribute available, create a `{self.__class__.__name__}` subclass with a custom '
            '`serialize_run_context` class method that returns a mapping that includes the attribute.'
        )

    def _expose_field(self, name: str) -> None:
        """Mark a framework-attached field as readable after deserialization."""
        instance_fields = object.__getattribute__(self, '__dataclass_fields__')
        instance_fields[name] = RunContext.__dataclass_fields__[name]

    @property
    def attributed_capability_id(self) -> str | None:
        """Not supported inside a durable unit: reading it raises a `UserError`."""
        raise UserError(
            f'`attributed_capability_id` is not supported on {self.__class__.__name__!r} inside a durable unit. '
            'Read it outside the unit, such as in a capability hook.'
        )

    @property
    def _model_call_args(self) -> dict[str, Any]:
        """The arguments of the model's call, looked up at dispatch for a tool with an MCP Apps UI.

        The unit gets no message history, so without the snapshot the base property finds the call only if a custom
        `serialize_run_context` carries `messages`.
        """
        if (snapshot := self.__dict__.get('_model_call_args')) is not None:
            return snapshot
        return super()._model_call_args

    @property
    def available_tool_names(self) -> set[str]:
        """The availability snapshot serialized at dispatch time.

        Live tool state doesn't cross the boundary, but availability was already resolved when the
        unit was dispatched — so the name form of
        [`is_tool_available`][pydantic_ai.tools.RunContext.is_tool_available] answers correctly
        for always-visible tools too, instead of degrading to the `discovered_tool_names`
        fallback. Custom subclasses whose `serialize_run_context` doesn't carry the snapshot
        keep the base fallback behavior.
        """
        if (snapshot := self.__dict__.get('available_tool_names')) is not None:
            return snapshot
        return super().available_tool_names

    def tool_name_for_kind(self, kind: ToolKindLike) -> str | None:
        """The name of the tool with this kind, from the snapshot serialized at dispatch time.

        The tool manager doesn't cross the boundary, but the step's tools were resolved when the unit
        was dispatched, so a tool result built in the unit can still name another tool by kind.
        Custom subclasses whose `serialize_run_context` doesn't carry the snapshot keep the base
        behavior, which returns `None` without a tool manager.
        """
        if (snapshot := self.__dict__.get('_tool_names_by_kind')) is not None:
            return snapshot.get(_messages._tool_kind_id(kind))  # pyright: ignore[reportPrivateUsage]
        return super().tool_name_for_kind(kind)

    @property
    def active_capability_ids(self) -> set[str]:
        """The set of active capability ids serialized at dispatch time.

        The `capabilities` registry itself can't cross the boundary, but the ids it resolves to
        can, so [`is_tool_available`][pydantic_ai.tools.RunContext.is_tool_available] still
        answers for a capability-owned tool instead of raising. Custom subclasses whose
        `serialize_run_context` doesn't carry the snapshot fall back to the base property, which
        reads the registry and raises inside a unit.
        """
        if (snapshot := self.__dict__.get('active_capability_ids')) is not None:
            return snapshot
        return super().active_capability_ids

    @property
    def _deferred_capability_ids(self) -> set[str]:
        """The set of on-demand capability ids serialized at dispatch time.

        `is_tool_available` needs the *configured* shape of a capability, not just what history says
        was loaded, and reads it from the registry — which cannot cross the boundary. Carrying the
        ids keeps a loaded capability's own tools answering as available inside a unit instead of
        falling back to a reveal marker that, for these tools, nothing can regenerate. Custom
        subclasses whose `serialize_run_context` omits the snapshot fall back to the base property,
        which reads the registry and raises inside a unit.
        """
        if (snapshot := self.__dict__.get('_deferred_capability_ids')) is not None:
            return snapshot
        return super()._deferred_capability_ids

    @overload
    async def emit(self, event: CustomEventT, /) -> CustomEventT: ...

    @overload
    async def emit(self, event: CapabilityEventT, /) -> CapabilityEventT: ...

    async def emit(self, event: CustomEvent | CapabilityEvent, /) -> CustomEvent | CapabilityEvent:
        """Record the event in the durable unit's result, or reject it where nothing carries it back.

        The run's event stream isn't reachable from inside the unit, so a unit whose result carries its side
        effects records the event, and the container emits it when it gets the result. Elsewhere, and for an
        event dispatched immediately, raising beats silently dropping the event.
        """
        if self._record_in_durable_unit(event, attributed=False):
            return event
        raise UserError(
            'Emitting events inside a durable unit that runs outside the run is only supported from a tool call or '
            'a capability durable operation that a durability capability runs, whose result carries them to the '
            "run, and not for an event that's dispatched immediately or from a deprecated wrapper agent's units. "
            'Emit events from capability hooks instead.'
        )

    @classmethod
    def serialize_run_context(cls, ctx: RunContext[Any]) -> dict[str, Any]:
        """Serialize the run context to a `dict[str, Any]`.

        The values are Python objects (`RunUsage`, sets, `datetime`): engines encode the mapping
        with their own codec, and `__init__` turns their JSON shapes back into the real types.
        """
        serialized: dict[str, Any] = {
            'run_id': ctx.run_id,
            'conversation_id': ctx.conversation_id,
            'metadata': ctx.metadata,
            'retries': ctx.retries,
            'tool_call_id': ctx.tool_call_id,
            'tool_name': ctx.tool_name,
            'tool_call_approved': ctx.tool_call_approved,
            'tool_call_metadata': ctx.tool_call_metadata,
            'retry': ctx.retry,
            'max_retries': ctx.max_retries,
            'run_step': ctx.run_step,
            'partial_output': ctx.partial_output,
            'trace_include_content': ctx.trace_include_content,
            'instrumentation_version': ctx.instrumentation_version,
            'usage': ctx.usage,
            'usage_limits': reserved_usage_limits(ctx.usage, ctx.usage_limits),
            'deadline': ctx.deadline,
            'loaded_capability_ids': ctx.loaded_capability_ids,
            'discovered_tool_names': ctx.discovered_tool_names,
            # The dispatch-time widening of the two sets above, which `is_tool_available` reads for
            # a call the model has already made. Carried so a tool asking whether it may run gets
            # the same answer inside a unit as it would in-process.
            '_anchored_evidence': ctx._anchored_evidence,
            # A resolved snapshot: at dispatch time live tool state exists, so this carries the
            # always-visible tools that the in-unit `discovered_tool_names` fallback misses.
            'available_tool_names': ctx.available_tool_names,
            # What `tool_name_for_kind` answers from inside the unit, resolved while the step's
            # tools are live: the first tool of each kind, in the order `ctx.tools` lists them.
            '_tool_names_by_kind': _tool_names_by_kind(ctx),
            # Likewise a snapshot rather than the registry: these ids are plain strings, while the
            # capability objects they key are not serializable. `is_tool_available` consults this
            # for any capability-owned tool, so without it the definition form — the form the docs
            # send toolset authors to — raises inside a unit instead of answering.
            'active_capability_ids': ctx.active_capability_ids,
            # The configured on-demand set, which `is_tool_available` consults to tell a loaded
            # deferred capability (whose load is itself the reveal for its tools) from one that has
            # since been reconfigured always-on. Derived from the registry, so it must travel too.
            '_deferred_capability_ids': ctx._deferred_capability_ids,
            'capability_active': ctx.capability_active,
        }
        # The capabilities unloaded from code, read from history, which the unit doesn't get: a deferred capability's
        # toolset listed there offers an unloaded capability's tools as the model was last given them. Only when there
        # are any, so a payload for a run without one is unchanged.
        if code_unloaded := context_code_unloaded_capability_ids(ctx):
            serialized['_code_unloaded_capability_ids'] = code_unloaded
        # Only the reference crosses into the unit; the live handle stays in the container, and
        # `__init__` supplies the inert default when no reference was serialized.
        if (workspace_ref := ctx.workspace.ref) is not None:
            serialized['workspace_ref'] = workspace_ref
        # An identifier only, never the proxy: its credentials stay out of the payload, and the unit rebuilds the
        # proxy from the agent's capabilities and checks that it is this one.
        if ctx.network.proxy is not None:
            serialized['_egress_fingerprint'] = egress_fingerprint(ctx.network.proxy)
        # Only when set, so a payload for a run without a `user_id` is unchanged.
        if ctx.user_id is not None:
            serialized['user_id'] = ctx.user_id
        # Set while a dynamic toolset under a name-changing wrapper is listed, so a `prepare` that
        # runs in the unit reads its tool's own retry count.
        if tool_name_path := ctx._tool_name_path:
            serialized['_tool_name_path'] = tool_name_path
        # The serialized `tool_access='copy'` capability state, which the unit works on a copy of. Left out when there
        # is none, so payloads of runs that don't use it are unchanged.
        if (run_state := ctx._run_state) is not None and (capability_state := run_state.snapshot()):
            serialized['_capability_state'] = capability_state
        # Carried only in a traced run, so an untraced run's payload doesn't change: span creation in the unit reads
        # them, and nothing else may, as their ids differ on every attempt and replay.
        if (run_span := ctx.instrumentation.run_span) is not None:
            serialized['_run_span'] = run_span
        if (tool_call_span := ctx.instrumentation.tool_call_span) is not None:
            serialized['_tool_call_span'] = tool_call_span
        # New dispatches on legacy runs can reach a worker that saw none of the preceding calls.
        if (refusal := ctx._tool_refusal) is not None:
            serialized['_tool_refusal'] = refusal
        # Only when the harness set a managed layer for this call, so every other payload is unchanged.
        if (layers := permission_layers(ctx)) is not None:
            serialized['_permission_layers'] = layers
        if (tool_def := _dispatched_tool_def(ctx)) is not None:
            # The capability the dispatched tool belongs to, `None` for the application's, which `attributed_to`
            # reads as it would from the tool manager in-process. Carried only when the tool is known, so a unit
            # without it can't be mistaken for an application tool's.
            serialized['_tool_capability_id'] = tool_def.capability_id
            # `MCPAppToolResult.tool_input` is built from the model's call, which the unit has no history to find.
            # Carried only for a tool with an MCP Apps UI, so other payloads don't grow.
            if app_resource_uri(tool_def) is not None:
                serialized['_model_call_args'] = ctx._model_call_args
        return serialized

    @classmethod
    def deserialize_run_context(cls, ctx: dict[str, Any], deps: Any) -> DurableRunContext[Any]:
        """Deserialize the run context from a `dict[str, Any]`."""
        return cls(**ctx, deps=deps)

    @classmethod
    def restore(
        cls,
        serialized: Mapping[str, Any],
        *,
        deps: Any,
        agent: AbstractAgent[Any, Any] | None,
        engine_spec: DurabilityEngineSpec,
    ) -> RunContext[Any]:
        """Rebuild a run context worker-side and attach the worker's agent.

        Calls the (potentially user-overridden) `deserialize_run_context`, then sets `agent` and
        `root_capability` so custom subclasses don't need to know about either. Setting
        `root_capability` lets the durability capability fire the capability chain against the live
        model stream inside the unit. The workspace is rebuilt from its serialized
        [`WorkspaceRef`][pydantic_ai.workspaces.WorkspaceRef], and `pending_messages` and `_compaction_requests` get
        guards so `ctx.enqueue()` and `ctx.request_compaction()` raise the shared explanations worded with
        `engine_spec`'s nouns. A [`CapabilityState`][pydantic_ai.capabilities.CapabilityState] declared with
        `tool_access='copy'` reads a copy of the value serialized at dispatch, and any other raises the same way.
        `ctx.validation_context` is rebuilt from the agent's `validation_context` setting the first
        time it's read.
        """
        ctx = cls.deserialize_run_context(dict(serialized), deps=deps)
        if agent is not None:
            ctx.__dict__['agent'] = agent
            ctx.__dict__['root_capability'] = agent.root_capability
            _restore_workspace(ctx, agent, engine_spec)
        _restore_network(ctx, agent, engine_spec)
        # `pending_messages` isn't serialized across the boundary, and any code running inside a unit
        # (a tool, a `process_tool_call` hook, an `event_stream_handler`) has its result replayed
        # without re-running it, so an enqueue would be dropped.
        ctx.__dict__['pending_messages'] = EnqueueGuard(
            engine_spec.durable_unit_noun, engine_spec.durable_container_noun
        )
        # The same goes for a compaction request: the run would never see it.
        ctx.__dict__['_compaction_requests'] = CompactionRequestGuard(
            compaction_request_not_supported_message(engine_spec.durable_unit_noun, engine_spec.durable_container_noun)
        )
        # Capability state stays in the container's memory: the unit works on copies of the `tool_access='copy'`
        # state serialized at dispatch, and reading any other state explains why it can't, rather than the field
        # guard's advice to carry the field.
        ctx.__dict__['_run_state'] = UnitCapabilityState(
            ctx.__dict__.pop('_capability_state', None) or {},
            engine_spec.durable_unit_noun,
            engine_spec.durable_container_noun,
        )
        ctx._expose_field('_run_state')
        return ctx


def _restore_network(
    ctx: DurableRunContext[Any], agent: AbstractAgent[Any, Any] | None, engine_spec: DurabilityEngineSpec
) -> None:
    """Rebuild `ctx.network` through the worker's capabilities, and refuse a run whose proxy they don't reproduce.

    The proxy itself never crosses the boundary, since it carries credentials. A run under an `Egress` that the
    worker's agent doesn't have, or has with another proxy, would otherwise download directly or through a
    different proxy.
    """
    carried = ctx.__dict__.pop('_egress_fingerprint', None)
    network = Network() if agent is None else agent.root_capability._configure_network(ctx, Network())  # pyright: ignore[reportPrivateUsage]
    if (egress_fingerprint(network.proxy) if network.proxy is not None else None) != carried:
        if agent is None:
            raise UserError(
                f'Under {engine_spec.engine_name}, a durable {engine_spec.durable_unit_noun} that ran under `Egress` '
                "cannot rebuild its egress proxy without an `agent`: attach the worker's agent when restoring the "
                'run context.'
            )
        if carried is None:
            raise UserError(
                f"This worker's agent configures `Egress`, but the {engine_spec.engine_name} "
                f'{engine_spec.durable_unit_noun} carried no egress fingerprint: either the run started without '
                '`Egress`, or a custom `DurableRunContext.serialize_run_context` omitted the base fields (call '
                '`super().serialize_run_context(ctx)`).'
            )
        raise UserError(
            f'Under {engine_spec.engine_name}, `Egress` comes from the capabilities the agent is built with, because '
            f'each durable {engine_spec.durable_unit_noun} rebuilds it from them. This run used a different egress '
            "proxy: list `Egress` in the agent's own capabilities, not passed to the run or returned by a capability "
            'function.'
        )
    ctx.__dict__['network'] = network
    ctx._expose_field('network')  # pyright: ignore[reportPrivateUsage]


def _restore_workspace(ctx: RunContext[Any], agent: AbstractAgent[Any, Any], engine_spec: DurabilityEngineSpec) -> None:
    """Rebuild `ctx.workspace` from the serialized `WorkspaceRef` through the worker's capabilities.

    The same selection the container made, minus the durable wrapper: the unit is the durable
    unit, so its calls reach the backend directly. Policy the capabilities apply (a
    `ReadOnlyWorkspace`, a user wrapper) comes back with it, which is why the ref alone crosses. A
    workspace the subclass already restored is left alone, and a payload without a ref keeps the
    placeholder: the run has no workspace, or a fresh one whose `ensure` unit is the one building it.
    """
    workspace = ctx.__dict__.get('workspace')
    ref = ctx.__dict__.get('workspace_ref')
    if not isinstance(workspace, Workspace) or workspace.backend is not NO_WORKSPACE:
        return
    if not isinstance(ref, WorkspaceRef):
        return
    restored = select_workspace(agent.root_capability, ctx, ref=ref)
    if restored is None:
        restored = Workspace(
            UnavailableWorkspace(
                f'No capability on agent {agent.name!r} can supply workspace {ref.id!r} from provider '
                f'{ref.provider!r} inside this {engine_spec.engine_name} {engine_spec.durable_unit_noun}: every '
                f'`get_workspace` returned `None`. The worker must be constructed with the same workspace '
                f'capabilities as the {engine_spec.durable_container_noun}.'
            )
        )
    ctx.__dict__['workspace'] = restored


def _dispatched_tool_def(ctx: RunContext[Any]) -> ToolDefinition | None:
    """The definition of the tool the tool manager dispatched this context for, or `None` outside a tool call."""
    if (tool_manager := ctx.tool_manager) is None or (tool_name := ctx._dispatched_tool_name) is None:  # pyright: ignore[reportPrivateUsage]
        return None
    return tool_manager.get_tool_def(tool_name)


def _tool_names_by_kind(ctx: RunContext[Any]) -> dict[str, str]:
    names: dict[str, str] = {}
    for name, tool_def in ctx.tools.items():
        if tool_def.tool_kind is not None:
            names.setdefault(tool_def.tool_kind, name)
    return names


def restore_tracer(ctx: RunContext[Any], agent: AbstractAgent[Any, Any] | None) -> None:
    """Give `ctx.tracer` the tracer the worker's agent would trace a run with.

    A run always has a tracer, a no-op one when it isn't instrumented, so tools open spans without checking
    for one. The live tracer can't cross the durable unit boundary, so it's resolved here the way model units
    resolve their instrumentation: from the worker's agent, which can't see an `Instrumentation` passed to a
    single `run()`. A tracer the subclass already restored is left alone, and so is the content flag beside it.

    The run's `trace_include_content` crosses the boundary, but the unit's spans go to this worker's
    tracer, so they record content only if this worker's instrumentation allows it too, as model requests do.
    """
    if 'tracer' in ctx.__dict__:
        return
    settings = agent_instrumentation_settings(agent) if agent is not None else None
    # Always present: a payload that doesn't carry it gets `False` (see `_DEFAULTED_UNLESS_CARRIED`).
    ctx.trace_include_content = ctx.trace_include_content and settings is not None and settings.include_content
    ctx.__dict__['tracer'] = settings.tracer if settings is not None else NoOpTracer()
    assert isinstance(ctx, DurableRunContext)
    ctx._expose_field('tracer')  # pyright: ignore[reportPrivateUsage]
