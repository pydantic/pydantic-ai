"""Dynamic output capability: let an agent author and activate its own Pydantic output model."""

from __future__ import annotations

import importlib.util
from collections.abc import Sequence
from contextvars import ContextVar
from copy import copy
from dataclasses import KW_ONLY, dataclass, field, replace
from pathlib import Path
from typing import TYPE_CHECKING, Any, ClassVar, Literal

import anyio.to_thread
from pydantic import BaseModel, ConfigDict, GetCoreSchemaHandler
from pydantic_core import core_schema

from pydantic_ai.capabilities import AbstractCapability, CapabilityState, durable_operation
from pydantic_ai.capabilities.abstract import (
    _EXECUTED_ARGS_HOOKS,  # pyright: ignore[reportPrivateUsage]
    _overrides_any,  # pyright: ignore[reportPrivateUsage]
)
from pydantic_ai.exceptions import UserError
from pydantic_ai.messages import ToolReturn
from pydantic_ai.output import OutputContext, ToolOutput
from pydantic_ai.tools import AgentDepsT, RunContext, ToolDefinition
from pydantic_ai.toolsets import AgentToolset
from pydantic_ai.workspaces import Workspace, WorkspaceBackend
from pydantic_ai_harness._combine import one_per_id
from pydantic_ai_harness._durable import RetryRequest
from pydantic_ai_harness._typeguards import is_str_keyed_dict
from pydantic_ai_harness._workspace import confines_commands
from pydantic_ai_harness.dynamic_output._codegen import OutputModelError, normalize_schema_name
from pydantic_ai_harness.dynamic_output._store import (
    AuthoredOutputModel,
    OutputModelRecord,
    OutputModelStore,
    load_model_from_source,
    load_record,
    module_path,
    read_module_source,
)
from pydantic_ai_harness.dynamic_output._toolset import (
    DYNAMIC_OUTPUT_AUTHORED_RECORD_KEY,
    DYNAMIC_OUTPUT_TOOL_METADATA_KEY,
    DynamicOutputOperations,
    DynamicOutputToolset,
)

if TYPE_CHECKING:
    from pydantic_ai._instructions import AgentInstructions
    from pydantic_ai.capabilities.abstract import RawOutput, ValidatedToolArgs, WrapOutputValidateHandler
    from pydantic_ai.messages import ToolCallPart

_PLACEHOLDER_SCHEMA_MARKER = 'x-pydantic-ai-dynamic-output-placeholder'
"""Schema marker binding `DynamicOutput.placeholder_output_type()` to its owning capability's `id`."""

_REWRITTEN_OUTPUT_METADATA_KEY = 'dynamic_output_target'
"""Metadata key placed on rewritten placeholder tool definitions, pinning `(capability_id, module_file, class_name, mtime_ns, size)`."""

_ACTIVE_OUTPUT_MODEL: ContextVar[tuple[type[BaseModel], bool] | None] = ContextVar(
    '_dynamic_output_active_model', default=None
)
"""Task-local `(model_cls, partial)` bound by `wrap_output_validate` for `DynamicOutputPlaceholder` validation."""

_DEFAULT_GUIDANCE = (
    'You can author and evolve your structured output schema at runtime with '
    '`author_output_schema(name, json_schema)`. Provide a valid JSON Schema object (`"type": "object"`) '
    'with a clear `title`, `description`, `properties`, and `required` fields; external `$ref` pointers and '
    'extension keywords are not allowed. The schema is linted, compiled into a Pydantic v2 model, returned as '
    'Python source, and activated immediately as the single active dynamic output tool for this run '
    '(deactivating any previously active schema). Re-authoring under the same name saves a new version '
    '(`v2`, `v3`, ...) rather than overwriting earlier versions; prefer small, backward-compatible evolutions '
    'over rewrites. Use `list_output_schemas` and `deactivate_output_schema` to inspect or deactivate authored schemas.'
)


class DynamicOutputPlaceholder(BaseModel):
    """Placeholder `BaseModel` slot rewritten by `DynamicOutput` once an output schema is active."""

    model_config = ConfigDict(extra='allow')

    @classmethod
    def __get_pydantic_core_schema__(
        cls,
        source_type: object,
        handler: GetCoreSchemaHandler,
    ) -> core_schema.CoreSchema:
        def _validate(
            value: object,
            _inner: core_schema.ValidatorFunctionWrapHandler,
            info: core_schema.ValidationInfo,
        ) -> object:
            active = _ACTIVE_OUTPUT_MODEL.get()
            if active is None:
                raise ValueError('No active dynamic output model is bound.')
            model_cls, partial = active
            allow_partial: Literal['off', 'trailing-strings'] = 'trailing-strings' if partial else 'off'
            return model_cls.__pydantic_validator__.validate_python(
                value,
                allow_partial=allow_partial,
                context=info.context,
                by_name=True,
                by_alias=True,
            )

        return core_schema.with_info_wrap_validator_function(_validate, handler(source_type))


class _ActiveOutputToolSpec(BaseModel):
    """Serializable projection of the active authored model used to rewrite the placeholder tool."""

    module_file: str
    class_name: str
    mtime_ns: int
    size: int
    description: str | None
    json_schema: dict[str, object]


class _ModuleSourceSnapshot(BaseModel):
    """Serializable snapshot of a module file read in a durable operation for deterministic workflow replay."""

    resolved_path: str
    mtime_ns: int
    size: int
    source: str


@dataclass
class _RunOutput:
    """The output model a run has active, and the models it has loaded for output validation."""

    record: OutputModelRecord | None = None
    """Active output model pinned to this run so concurrent runs over `directory` stay isolated."""

    initialized: bool = False
    """Whether this run has captured its starting active record from `manifest.json`."""

    validated_models: dict[tuple[str, str, int, int], type[BaseModel]] = field(
        default_factory=dict[tuple[str, str, int, int], type[BaseModel]]
    )
    """`(module_file, class_name, mtime_ns, size)` already checked and loaded for output validation."""


def _ensure_dependencies() -> None:
    missing = [
        pkg
        for pkg, mod in (('datamodel-code-generator', 'datamodel_code_generator'), ('jsonschema', 'jsonschema'))
        if importlib.util.find_spec(mod) is None
    ]
    if missing:
        names = ' and '.join(f'`{pkg}`' for pkg in missing)
        raise ImportError(
            f'{names} {"is" if len(missing) == 1 else "are"} required for `DynamicOutput`. '
            'Install `pydantic-ai-harness[dynamic-output]`.'
        )


def _is_placeholder_tool(tool_def: ToolDefinition, capability_id: str | None) -> bool:
    schema = tool_def.parameters_json_schema
    return _PLACEHOLDER_SCHEMA_MARKER in schema and schema[_PLACEHOLDER_SCHEMA_MARKER] == capability_id


def _target_from_output_context(
    output_context: OutputContext,
    *,
    capability_id: str | None,
) -> tuple[str, str, int, int] | None:
    tool_def = output_context.tool_def
    if tool_def is None or not tool_def.metadata:
        return None
    target = tool_def.metadata.get(_REWRITTEN_OUTPUT_METADATA_KEY)
    if not is_str_keyed_dict(target) or target.get('capability_id') != capability_id:
        return None
    module_file = target.get('module_file')
    class_name = target.get('class_name')
    mtime_ns = target.get('mtime_ns')
    size = target.get('size')
    assert (
        isinstance(module_file, str)
        and isinstance(class_name, str)
        and isinstance(mtime_ns, int)
        and isinstance(size, int)
    )
    return module_file, class_name, mtime_ns, size


@dataclass
class DynamicOutput(AbstractCapability[AgentDepsT]):
    """Let an agent author, persist, and immediately activate its own Pydantic output model.

    Exposes `author_output_schema(name, json_schema)`, `list_output_schemas`, and
    `deactivate_output_schema`. Authoring lints the JSON Schema, compiles it into a plain
    Pydantic v2 module (`<name>.v<version>.py`) indexed by `manifest.json`, verifies the
    generated AST before execution, returns the generated Python source, and activates the
    model immediately for this run (each run stays isolated from concurrent runs, while
    changes persist for future runs).

    To end the same run with the newly authored model, attach `dynamic_output.placeholder_output_type()`
    (a `ToolOutput[BaseModel]` slot bound to this instance) to the agent's `output_type`:

    ```python
    from pathlib import Path

    from pydantic_ai import Agent
    from pydantic_ai.capabilities import LocalWorkspace

    from pydantic_ai_harness import DynamicOutput

    dynamic_output = DynamicOutput(directory=Path('.output_models'))
    agent = Agent(
        'anthropic:claude-sonnet-5-5',
        capabilities=[LocalWorkspace('.'), dynamic_output],
        output_type=[str, dynamic_output.placeholder_output_type()],
    )
    ```

    Only this instance's placeholder slot is touched; any other output types on the agent
    are left unchanged. While no authored model is active for the run, the placeholder slot
    is hidden so it cannot be submitted prematurely. Once active, the placeholder slot exposes
    the authored model's schema, validation errors surface as normal output retries, and other
    capabilities' output hooks remain intact.

    Because generated and hand-edited `.py` modules in `directory` are imported into the agent's
    own process, runs, authoring tools, output validation, and
    `await dynamic_output.active_output_type(workspace)` require a writable `LocalWorkspace`
    granting `'operator'` authority to `directory` and to each selected module file (and its
    resolved symlink target).
    """

    directory: Path
    """Directory holding `<name>.v<version>.py` modules and `manifest.json`.

    A path on the machine running the agent, relative to the process's current directory,
    not a workspace path. Must have `'operator'` authority in the run's workspace.
    """

    guidance: str | None = None
    """Static system-prompt guidance on authoring output schemas. Cache-stable.
    Leave `None` for the default text, or set `''` to omit guidance entirely."""

    _: KW_ONLY
    id: str | None = 'dynamic_output'
    """Stable identity for durable execution and duplicate-capability checks."""

    _toolset: DynamicOutputToolset[AgentDepsT] | None = field(default=None, init=False, repr=False, compare=False)
    """Toolset built once, so durable execution sees the toolset it registered."""

    # Only hooks read and change it, in the run's own code, which a durable engine replays, so the default
    # `tool_access='refuse'` keeps it out of every durable unit's payload. The loaded model classes couldn't cross one.
    _run_output: ClassVar[CapabilityState[_RunOutput]] = CapabilityState(_RunOutput)

    def placeholder_output_type(self, *, name: str | None = None) -> ToolOutput[BaseModel]:
        """Return a `ToolOutput[BaseModel]` slot bound to this `DynamicOutput` instance.

        Include it in `Agent(..., output_type=[str, dynamic_output.placeholder_output_type()])` (or as the
        sole `output_type`). Its static type is `BaseModel`, matching the authored `BaseModel` instance
        returned at runtime, and `ToolOutput` guarantees tool output mode even on providers that default
        to native structured output.
        """
        capability_id = self.id

        class _BoundDynamicOutputPlaceholder(DynamicOutputPlaceholder):
            model_config = ConfigDict(
                extra='allow',
                json_schema_extra={_PLACEHOLDER_SCHEMA_MARKER: capability_id},
            )

        _BoundDynamicOutputPlaceholder.__name__ = DynamicOutputPlaceholder.__name__
        return ToolOutput(
            _BoundDynamicOutputPlaceholder,
            name=name,
            description='Placeholder output slot rewritten once an output schema is active.',
        )

    @classmethod
    def combine(cls, capabilities: Sequence[AbstractCapability[AgentDepsT]]) -> AbstractCapability[AgentDepsT]:
        """Two under one `id` are one configuration stated twice; two that disagree raise rather than merge."""
        return one_per_id(capabilities)

    async def for_run(self, ctx: RunContext[AgentDepsT]) -> DynamicOutput[AgentDepsT]:
        """Return a copy per registration, as the run's state is kept per instance.

        An instance registered twice (with `id=None`, under two `PrefixTools`) would otherwise share one pinned record,
        so one registration deactivating a schema would make the other report it as unknown.
        """
        self.get_toolset()
        return copy(self)

    @property
    def store(self) -> OutputModelStore:
        """The disk-backed store for authoring, listing, deactivating, and inspecting manifest records."""
        return OutputModelStore(Path(self.directory))

    async def active_output_type(self, workspace: WorkspaceBackend) -> type[BaseModel] | None:
        """Return the active authored `type[BaseModel]` after verifying `workspace` grants operator authority."""
        ws = workspace if isinstance(workspace, Workspace) else Workspace(workspace)
        await self._check_workspace(ws)
        record = await anyio.to_thread.run_sync(self.store.active_record, abandon_on_cancel=True)
        if record is None:
            return None
        await self._check_module_path(ws, record.module_file)
        model_cls, _ = await anyio.to_thread.run_sync(load_record, self.store, record, abandon_on_cancel=True)
        return model_cls

    async def _ensure_run_record(self, ctx: RunContext[AgentDepsT]) -> OutputModelRecord | None:
        run_output = self._run_output(ctx)
        if not run_output.initialized:
            run_output.record = await self._active_record()
            run_output.initialized = True
        return run_output.record

    async def before_run(self, ctx: RunContext[AgentDepsT]) -> None:
        """Check optional dependencies, workspace trust boundary, and capture the starting active model."""
        _ensure_dependencies()
        await self._check_workspace(ctx.workspace)
        await self._ensure_run_record(ctx)

    def _tool_kind(self, tool_def: ToolDefinition) -> str | None:
        if not tool_def.metadata:
            return None
        info = tool_def.metadata.get(DYNAMIC_OUTPUT_TOOL_METADATA_KEY)
        if not is_str_keyed_dict(info) or info.get('capability_id') != self.id:
            return None
        kind = info.get('kind')
        assert isinstance(kind, str)
        return kind

    @property
    def _can_change_executed_args(self) -> bool:
        # These execute hooks hand the arguments on unchanged.
        return _overrides_any(self, DynamicOutput, _EXECUTED_ARGS_HOOKS)

    async def before_tool_execute(
        self,
        ctx: RunContext[AgentDepsT],
        *,
        call: ToolCallPart,
        tool_def: ToolDefinition,
        args: ValidatedToolArgs,
    ) -> ValidatedToolArgs:
        """Re-check dependencies and workspace boundary when loaded lazily via `defer_loading=True`."""
        if self._tool_kind(tool_def) is not None:
            _ensure_dependencies()
            await self._check_workspace(ctx.workspace)
        return args

    async def _handle_deactivate(self, ctx: RunContext[AgentDepsT], name: str) -> str:
        try:
            slug, _ = normalize_schema_name(name)
        except ValueError:
            return f'No active output schema named {name!r}.'
        pinned = await self._ensure_run_record(ctx)
        if pinned is None or pinned.name != slug:
            return f'No active output schema named {name!r}.'
        await self._deactivate(slug, pinned.module_file)
        run_output = self._run_output(ctx)
        run_output.record = None
        run_output.initialized = True
        return f'Output schema {name!r} deactivated; no authored output schema is currently active.'

    async def after_tool_execute(
        self,
        ctx: RunContext[AgentDepsT],
        *,
        call: ToolCallPart,
        tool_def: ToolDefinition,
        args: ValidatedToolArgs,
        result: Any,
    ) -> Any:
        """Update this run's pinned active model from authoring tools and execute run-scoped deactivation."""
        kind = self._tool_kind(tool_def)
        if kind == 'deactivate':
            name = args['name']
            assert isinstance(name, str)
            return await self._handle_deactivate(ctx, name)
        if kind != 'author':
            return result
        raw_result: object = result
        raw_record = (
            raw_result.metadata.get(DYNAMIC_OUTPUT_AUTHORED_RECORD_KEY)
            if isinstance(raw_result, ToolReturn) and is_str_keyed_dict(raw_result.metadata)
            else None
        )
        record = OutputModelRecord.model_validate(raw_record) if raw_record is not None else await self._active_record()
        run_output = self._run_output(ctx)
        run_output.record = record
        run_output.initialized = True
        return result

    async def _check_operator_path(self, workspace: Workspace, written: str, *, label: str) -> None:
        for path in dict.fromkeys((written, await workspace.realpath(written))):
            authority = await workspace.authority_of(path)
            if authority != 'operator':
                raise UserError(
                    f"`DynamicOutput` executes Python modules in its {label} as the operator's, but "
                    f"{path!r} has `'{authority}'` authority in the workspace. Point `directory` at a "
                    "location controlled by the operator and give it `'operator'` in the workspace's "
                    "`authority` mapping, which a directory outside the workspace's working directory needs too."
                )

    async def _check_workspace(self, workspace: Workspace) -> None:
        """Raise unless the workspace is local, unsandboxed, writable, and gives `directory` `'operator'` authority."""
        if (
            workspace.ref is None
            or workspace.ref.provider != 'local'
            or workspace.read_only
            or confines_commands(workspace)
        ):
            raise UserError(
                '`DynamicOutput` imports generated and hand-edited Python modules into the agent process, '
                'so it only runs when the workspace is this machine and writable. Use a writable '
                "`LocalWorkspaceBackend('.')` as the run's `workspace=` and in `active_output_type`, "
                "or a `LocalWorkspace('.')` capability, not a sandbox or a read-only workspace."
            )
        written = await self._absolute_directory()
        await self._check_operator_path(workspace, written, label='`directory`')

    async def _check_module_path(self, workspace: Workspace, module_file: str) -> None:
        """Verify the specific selected module file (and its symlink target) also holds `'operator'` authority."""
        written = await self._absolute_module_path(module_file)
        await self._check_operator_path(workspace, written, label='module file')

    def get_instructions(self) -> AgentInstructions[AgentDepsT] | None:
        """Static, cache-stable guidance on the output-schema authoring tools."""
        guidance = _DEFAULT_GUIDANCE if self.guidance is None else self.guidance
        return guidance or None

    def get_toolset(self) -> AgentToolset[AgentDepsT] | None:
        """Toolset providing the schema-authoring tools over this capability's store."""
        if self._toolset is None:
            self._toolset = DynamicOutputToolset[AgentDepsT](
                id=self.id,
                operations=DynamicOutputOperations(
                    author=self._author,
                    list_all=self._list_all,
                ),
            )
        return self._toolset

    async def prepare_output_tools(
        self,
        ctx: RunContext[AgentDepsT],
        tool_defs: list[ToolDefinition],
    ) -> list[ToolDefinition]:
        """Hide placeholder output tools until active; rewrite only placeholder tools, leaving all others intact."""
        if not any(_is_placeholder_tool(td, self.id) for td in tool_defs):
            return tool_defs
        await self._check_workspace(ctx.workspace)
        record = await self._ensure_run_record(ctx)
        if record is None:
            return [td for td in tool_defs if not _is_placeholder_tool(td, self.id)]
        await self._check_module_path(ctx.workspace, record.module_file)
        spec = await self._load_output_schema(record)
        return [self._rewrite_placeholder(td, spec) if _is_placeholder_tool(td, self.id) else td for td in tool_defs]

    def _rewrite_placeholder(self, tool_def: ToolDefinition, spec: _ActiveOutputToolSpec) -> ToolDefinition:
        description = spec.description or f'Return structured output matching `{spec.class_name}`.'
        metadata = {
            **(tool_def.metadata or {}),
            _REWRITTEN_OUTPUT_METADATA_KEY: {
                'capability_id': self.id,
                'module_file': spec.module_file,
                'class_name': spec.class_name,
                'mtime_ns': spec.mtime_ns,
                'size': spec.size,
            },
        }
        return replace(
            tool_def,
            description=description,
            parameters_json_schema=spec.json_schema,
            outer_typed_dict_key=None,
            strict=None,
            metadata=metadata,
        )

    async def wrap_output_validate(
        self,
        ctx: RunContext[AgentDepsT],
        *,
        output_context: OutputContext,
        output: RawOutput,
        handler: WrapOutputValidateHandler,
    ) -> Any:
        """Bind the active authored `BaseModel` around core's placeholder validation so all hooks stay intact."""
        target = _target_from_output_context(output_context, capability_id=self.id)
        if target is None:
            return await handler(output)
        validated_models = self._run_output(ctx).validated_models
        model_cls = validated_models.get(target)
        if model_cls is None:
            await self._check_workspace(ctx.workspace)
            await self._check_module_path(ctx.workspace, target[0])
            snapshot = await self._read_module_source(target[0])
            model_cls = load_model_from_source(
                resolved_path=snapshot.resolved_path,
                source=snapshot.source,
                class_name=target[1],
                stamp=(snapshot.mtime_ns, snapshot.size),
            )
            validated_models[target] = model_cls
        token = _ACTIVE_OUTPUT_MODEL.set((model_cls, ctx.partial_output))
        try:
            return await handler(output)
        finally:
            _ACTIVE_OUTPUT_MODEL.reset(token)

    @durable_operation('absolute_directory')
    async def _absolute_directory(self) -> str:
        return str(await anyio.to_thread.run_sync(Path(self.directory).absolute))

    @durable_operation('absolute_module_path')
    async def _absolute_module_path(self, module_file: str) -> str:
        path = module_path(Path(self.directory), module_file)
        return str(await anyio.to_thread.run_sync(path.absolute))

    @durable_operation('author')
    async def _author(self, name: str, json_schema: dict[str, object]) -> AuthoredOutputModel | RetryRequest:
        try:
            return await anyio.to_thread.run_sync(self.store.author, name, json_schema, abandon_on_cancel=True)
        except (ValueError, OutputModelError) as exc:
            return RetryRequest(str(exc))

    @durable_operation('list_all')
    async def _list_all(self) -> list[OutputModelRecord]:
        return await anyio.to_thread.run_sync(self.store.list_all, abandon_on_cancel=True)

    @durable_operation('deactivate')
    async def _deactivate(self, name: str, module_file: str) -> bool:
        return await anyio.to_thread.run_sync(
            lambda: self.store.deactivate(name, module_file=module_file), abandon_on_cancel=True
        )

    @durable_operation('read_module_source')
    async def _read_module_source(self, module_file: str) -> _ModuleSourceSnapshot:
        return await anyio.to_thread.run_sync(self._snapshot_module_source, module_file, abandon_on_cancel=True)

    def _snapshot_module_source(self, module_file: str) -> _ModuleSourceSnapshot:
        resolved_path, (mtime_ns, size), source = read_module_source(Path(self.directory), module_file)
        return _ModuleSourceSnapshot(
            resolved_path=resolved_path,
            mtime_ns=mtime_ns,
            size=size,
            source=source,
        )

    @durable_operation('active_record')
    async def _active_record(self) -> OutputModelRecord | None:
        return await anyio.to_thread.run_sync(self.store.active_record, abandon_on_cancel=True)

    @durable_operation('load_output_schema')
    async def _load_output_schema(self, record: OutputModelRecord) -> _ActiveOutputToolSpec:
        return await anyio.to_thread.run_sync(self._read_output_schema, record, abandon_on_cancel=True)

    def _read_output_schema(self, record: OutputModelRecord) -> _ActiveOutputToolSpec:
        model_cls, (mtime_ns, size) = load_record(self.store, record)
        schema: dict[str, object] = dict(model_cls.model_json_schema(by_alias=False))
        raw_description = schema.pop('description', None)
        description = raw_description.strip() if isinstance(raw_description, str) and raw_description.strip() else None
        return _ActiveOutputToolSpec(
            module_file=record.module_file,
            class_name=record.class_name,
            mtime_ns=mtime_ns,
            size=size,
            description=description,
            json_schema=schema,
        )

    @classmethod
    def get_serialization_name(cls) -> str | None:
        """Not spec-serializable: the capability holds a live, disk-backed store."""
        return None
