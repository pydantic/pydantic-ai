"""Dynamic output capability: let an agent author and activate its own Pydantic output model."""

from __future__ import annotations

import importlib.util
import warnings
from collections.abc import Sequence
from dataclasses import KW_ONLY, dataclass, replace
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal

import anyio.to_thread
from pydantic import BaseModel
from pydantic.json_schema import JsonSchemaValue

from pydantic_ai import _utils
from pydantic_ai.capabilities import AbstractCapability, durable_operation
from pydantic_ai.exceptions import UserError
from pydantic_ai.output import OutputContext, StructuredDict
from pydantic_ai.tools import AgentDepsT, RunContext, ToolDefinition
from pydantic_ai.toolsets import AgentToolset
from pydantic_ai.workspaces import Workspace, WorkspaceBackend
from pydantic_ai_harness._combine import one_per_id
from pydantic_ai_harness._durable import RetryRequest
from pydantic_ai_harness._typeguards import is_str_keyed_dict
from pydantic_ai_harness.dynamic_output._codegen import OutputModelError
from pydantic_ai_harness.dynamic_output._store import AuthoredOutputModel, OutputModelRecord, OutputModelStore
from pydantic_ai_harness.dynamic_output._toolset import (
    DYNAMIC_OUTPUT_TOOL_METADATA_KEY,
    DynamicOutputOperations,
    DynamicOutputToolset,
)

if TYPE_CHECKING:
    from pydantic_ai._instructions import AgentInstructions
    from pydantic_ai.capabilities.abstract import RawOutput, ValidatedToolArgs, WrapOutputValidateHandler
    from pydantic_ai.messages import ToolCallPart

_REWRITTEN_OUTPUT_METADATA_KEY = 'dynamic_output_target'
"""Metadata key placed on the rewritten output tool definition, pinning `(module_file, class_name)`."""

_PLACEHOLDER_MARKER = '_is_dynamic_output_placeholder'

_DEFAULT_GUIDANCE = (
    'You can author and evolve your structured output schema at runtime with '
    '`author_output_schema(name, json_schema)`. Provide a valid JSON Schema object (`"type": "object"`) '
    'with a clear `title`, `description`, `properties`, and `required` fields; external `$ref` pointers are '
    'not allowed. The schema is linted, compiled into a Pydantic v2 model, returned as Python source, and '
    'activated immediately as your output tool for this run. Re-authoring under the same name saves a new '
    'version (`v2`, `v3`, ...) rather than overwriting earlier versions; prefer small, backward-compatible '
    'evolutions over rewrites. Use `list_output_schemas` and `deactivate_output_schema` to inspect or '
    'deactivate authored schemas.'
)


class _ActiveOutputToolSpec(BaseModel):
    """Serializable projection of the active authored model used to rewrite the output tool."""

    module_file: str
    class_name: str
    description: str | None
    json_schema: dict[str, object]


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


def _target_from_output_context(output_context: OutputContext) -> tuple[str, str] | None:
    tool_def = output_context.tool_def
    if tool_def is None or not tool_def.metadata:
        return None
    target = tool_def.metadata.get(_REWRITTEN_OUTPUT_METADATA_KEY)
    if not is_str_keyed_dict(target):
        return None
    module_file = target.get('module_file')
    class_name = target.get('class_name')
    assert isinstance(module_file, str) and isinstance(class_name, str)
    return module_file, class_name


@dataclass
class DynamicOutput(AbstractCapability[AgentDepsT]):
    """Let an agent author, persist, and immediately activate its own Pydantic output model.

    Exposes `author_output_schema(name, json_schema)`, `list_output_schemas`, and
    `deactivate_output_schema`. Authoring lints the JSON Schema, compiles it with
    `datamodel-code-generator` into a plain Pydantic v2 module (`<name>.v<version>.py`)
    indexed by `manifest.json`, returns the generated Python source, and activates the
    model immediately: `prepare_output_tools` rewrites the run's output tool definition
    in place, and output validation returns an instance of the authored `BaseModel`.

    To end the same run with the newly authored model, attach `DynamicOutput.placeholder_output_type()`
    as the agent's structured output slot:

    ```python
    from pathlib import Path

    from pydantic_ai import Agent
    from pydantic_ai.capabilities import LocalWorkspace
    from pydantic_ai_harness import DynamicOutput

    dynamic_output = DynamicOutput(directory=Path('.output_models'))
    agent = Agent(
        'anthropic:claude-sonnet-5-5',
        capabilities=[LocalWorkspace('.'), dynamic_output],
        output_type=[str, DynamicOutput.placeholder_output_type()],
    )
    ```

    While no authored model is active, `prepare_output_tools` drops all output tools so
    the placeholder cannot be submitted prematurely. Once a schema is authored, the
    first output tool is rewritten to match the model (dropping any extra structured
    output tool branches with a `UserWarning`). Incompatible with `NativeOutput` and
    `PromptedOutput`, which have no output tools to rewrite.

    Because generated and hand-edited `.py` modules in `directory` are imported into
    the agent's own process, a run refuses to start unless its workspace is a writable
    `LocalWorkspace` giving `directory` `'operator'` authority. Use
    `await dynamic_output.active_output_type(workspace)` to load the active model into
    another agent with the same workspace check.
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

    @staticmethod
    def placeholder_output_type() -> type[JsonSchemaValue]:
        """Return a permissive `StructuredDict` output type acting as the rewrite slot for `DynamicOutput`.

        Include it in `Agent(..., output_type=[str, DynamicOutput.placeholder_output_type()])` (or as the
        sole `output_type`) so an output tool exists for `prepare_output_tools` to rewrite once the agent
        authors a schema.
        """
        placeholder = StructuredDict(
            {'type': 'object', 'additionalProperties': True},
            name='DynamicOutputPlaceholder',
            description='Placeholder output slot rewritten once an output schema is active.',
        )
        setattr(placeholder, _PLACEHOLDER_MARKER, True)
        return placeholder

    @classmethod
    def combine(cls, capabilities: Sequence[AbstractCapability[AgentDepsT]]) -> AbstractCapability[AgentDepsT]:
        """Two under one `id` are one configuration stated twice; two that disagree raise rather than merge."""
        return one_per_id(capabilities)

    @property
    def store(self) -> OutputModelStore:
        """The disk-backed store. Its `active_output_type()` imports modules without checking workspace authority."""
        return OutputModelStore(Path(self.directory))

    async def active_output_type(self, workspace: WorkspaceBackend) -> type[BaseModel] | None:
        """Return the active authored `type[BaseModel]` after verifying `workspace` allows loading from `directory`."""
        await self._check_workspace(workspace if isinstance(workspace, Workspace) else Workspace(workspace))
        return await anyio.to_thread.run_sync(self.store.active_output_type, abandon_on_cancel=True)

    async def before_run(self, ctx: RunContext[AgentDepsT]) -> None:
        """Check optional dependencies and workspace trust boundary before the run starts."""
        _ensure_dependencies()
        await self._check_workspace(ctx.workspace)

    async def before_tool_execute(
        self,
        ctx: RunContext[AgentDepsT],
        *,
        call: ToolCallPart,
        tool_def: ToolDefinition,
        args: ValidatedToolArgs,
    ) -> ValidatedToolArgs:
        """Re-check dependencies and workspace boundary when loaded lazily via `defer_loading=True`."""
        if tool_def.metadata and tool_def.metadata.get(DYNAMIC_OUTPUT_TOOL_METADATA_KEY):
            _ensure_dependencies()
            await self._check_workspace(ctx.workspace)
        return args

    async def _check_workspace(self, workspace: Workspace) -> None:
        """Raise unless the workspace is local, writable, and grants `'operator'` authority to `directory`."""
        if workspace.ref is None or workspace.ref.provider != 'local' or workspace.read_only:
            raise UserError(
                '`DynamicOutput` imports generated and hand-edited Python modules into the agent process, '
                'so it only runs when the workspace is this machine and writable. Use a writable '
                "`LocalWorkspaceBackend('.')` as the run's `workspace=` and in `active_output_type`, "
                "or a `LocalWorkspace('.')` capability, not a sandbox or a read-only workspace."
            )
        written = await self._absolute_directory()
        for directory in dict.fromkeys((written, await workspace.realpath(written))):
            authority = await workspace.authority_of(directory)
            if authority != 'operator':
                raise UserError(
                    f"`DynamicOutput` executes Python modules in its `directory` as the operator's, but "
                    f"{directory!r} has `'{authority}'` authority in the workspace. Point `directory` at a "
                    "location controlled by the operator and give it `'operator'` authority with "
                    "`path_authority`, which a directory outside the workspace's working directory needs too."
                )

    def get_instructions(self) -> AgentInstructions[AgentDepsT] | None:
        """Static, cache-stable guidance on the output-schema authoring tools."""
        guidance = _DEFAULT_GUIDANCE if self.guidance is None else self.guidance
        return guidance or None

    def get_toolset(self) -> AgentToolset[AgentDepsT] | None:
        """Toolset providing the schema-authoring tools over this capability's store."""
        return DynamicOutputToolset[AgentDepsT](
            self.store,
            id=self.id,
            operations=DynamicOutputOperations(
                author=self._author,
                list_all=self._list_all,
                deactivate=self._deactivate,
            ),
        )

    async def prepare_output_tools(
        self,
        ctx: RunContext[AgentDepsT],
        tool_defs: list[ToolDefinition],
    ) -> list[ToolDefinition]:
        """Hide output tools until a model is active; once active, rewrite the first output tool in place."""
        if not tool_defs:
            return []
        await self._check_workspace(ctx.workspace)
        spec = await self._active_output_schema()
        if spec is None:
            return []
        if len(tool_defs) > 1:
            dropped = ', '.join(repr(td.name) for td in tool_defs[1:])
            warnings.warn(
                f'`DynamicOutput` rewrites only the first output tool (`{tool_defs[0].name}`) and dropped '
                f'additional output tools ({dropped}).',
                UserWarning,
                stacklevel=2,
            )
        first = tool_defs[0]
        description = spec.description or f'Return structured output matching `{spec.class_name}`.'
        metadata = {
            **(first.metadata or {}),
            _REWRITTEN_OUTPUT_METADATA_KEY: {
                'module_file': spec.module_file,
                'class_name': spec.class_name,
            },
        }
        return [
            replace(
                first,
                description=description,
                parameters_json_schema=spec.json_schema,
                outer_typed_dict_key=None,
                strict=None,
                metadata=metadata,
            )
        ]

    async def wrap_output_validate(
        self,
        ctx: RunContext[AgentDepsT],
        *,
        output_context: OutputContext,
        output: RawOutput,
        handler: WrapOutputValidateHandler,
    ) -> Any:
        """Validate rewritten non-placeholder output tools directly against the authored model."""
        target = _target_from_output_context(output_context)
        if target is None or getattr(output_context.output_type, _PLACEHOLDER_MARKER, False):
            return await handler(output)
        return await anyio.to_thread.run_sync(
            self._validate_raw_output,
            target,
            output,
            ctx.partial_output,
            ctx.validation_context,
            abandon_on_cancel=True,
        )

    async def after_output_validate(
        self,
        ctx: RunContext[AgentDepsT],
        *,
        output_context: OutputContext,
        output: Any,
    ) -> Any:
        """Validate parsed placeholder dicts into instances of the active authored `BaseModel`."""
        target = _target_from_output_context(output_context)
        if target is None or not getattr(output_context.output_type, _PLACEHOLDER_MARKER, False):
            return output
        return await anyio.to_thread.run_sync(
            self._validate_python_output,
            target,
            output,
            ctx.partial_output,
            ctx.validation_context,
            abandon_on_cancel=True,
        )

    def _validate_python_output(
        self,
        target: tuple[str, str],
        value: object,
        partial: bool,
        validation_context: object,
    ) -> BaseModel:
        model_cls = self.store.load_model_type(target[0], target[1])
        allow_partial: Literal['off', 'trailing-strings'] = 'trailing-strings' if partial else 'off'
        validated: object = model_cls.__pydantic_validator__.validate_python(
            value,
            allow_partial=allow_partial,
            context=validation_context,
            by_name=True,
            by_alias=True,
        )
        assert isinstance(validated, BaseModel)
        return validated

    def _validate_raw_output(
        self,
        target: tuple[str, str],
        raw: RawOutput,
        partial: bool,
        validation_context: object,
    ) -> BaseModel:
        model_cls = self.store.load_model_type(target[0], target[1])
        allow_partial: Literal['off', 'trailing-strings'] = 'trailing-strings' if partial else 'off'
        validator = model_cls.__pydantic_validator__
        if isinstance(raw, str):
            text = _utils.strip_markdown_fences(raw)
            validated: object = validator.validate_json(
                text or '{}',
                allow_partial=allow_partial,
                context=validation_context,
                by_name=True,
                by_alias=True,
            )
        else:
            validated = validator.validate_python(
                raw,
                allow_partial=allow_partial,
                context=validation_context,
                by_name=True,
                by_alias=True,
            )
        assert isinstance(validated, BaseModel)
        return validated

    @durable_operation('absolute_directory')
    async def _absolute_directory(self) -> str:
        return str(await anyio.to_thread.run_sync(Path(self.directory).absolute))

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
    async def _deactivate(self, name: str) -> bool:
        return await anyio.to_thread.run_sync(self.store.deactivate, name, abandon_on_cancel=True)

    @durable_operation('active_output_schema')
    async def _active_output_schema(self) -> _ActiveOutputToolSpec | None:
        return await anyio.to_thread.run_sync(self._read_active_output_schema, abandon_on_cancel=True)

    def _read_active_output_schema(self) -> _ActiveOutputToolSpec | None:
        loaded = self.store._load_active()  # pyright: ignore[reportPrivateUsage]
        if loaded is None:
            return None
        record, model_cls = loaded
        schema: dict[str, object] = dict(model_cls.model_json_schema(by_alias=False))
        raw_description = schema.pop('description', None)
        description = raw_description.strip() if isinstance(raw_description, str) and raw_description.strip() else None
        return _ActiveOutputToolSpec(
            module_file=record.module_file,
            class_name=record.class_name,
            description=description,
            json_schema=schema,
        )

    @classmethod
    def get_serialization_name(cls) -> str | None:
        """Not spec-serializable: the capability holds a live, disk-backed store."""
        return None
