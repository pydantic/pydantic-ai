"""Dynamic output toolset: internal tools for the model to author, list, and deactivate output schemas."""

from __future__ import annotations

from collections.abc import Awaitable, Callable
from dataclasses import dataclass

from pydantic_ai.messages import ToolReturn
from pydantic_ai.tools import AgentDepsT
from pydantic_ai.toolsets import FunctionToolset
from pydantic_ai_harness._durable import RetryRequest, raise_retry
from pydantic_ai_harness.dynamic_output._store import AuthoredOutputModel, OutputModelRecord

DYNAMIC_OUTPUT_TOOL_METADATA_KEY = 'dynamic_output_tool'
"""Marks this toolset's tools, under whatever name a wrapper gives them, for `DynamicOutput` to check."""

DYNAMIC_OUTPUT_AUTHORED_RECORD_KEY = 'dynamic_output_authored_record'
"""Metadata key carrying the authored `OutputModelRecord` back to `DynamicOutput.after_tool_execute`."""


@dataclass(frozen=True)
class DynamicOutputOperations:
    """Durable operations `DynamicOutput` routes its toolset's store reads and writes through."""

    author: Callable[[str, dict[str, object]], Awaitable[AuthoredOutputModel | RetryRequest]]
    list_all: Callable[[], Awaitable[list[OutputModelRecord]]]


class DynamicOutputToolset(FunctionToolset[AgentDepsT]):
    """Exposes `author_output_schema`, `list_output_schemas`, and `deactivate_output_schema`."""

    def __init__(
        self,
        *,
        id: str | None = None,
        operations: DynamicOutputOperations,
    ) -> None:
        super().__init__(id=id)
        self._operations = operations
        self.add_function(
            self.author_output_schema,
            name='author_output_schema',
            metadata={DYNAMIC_OUTPUT_TOOL_METADATA_KEY: {'kind': 'author', 'capability_id': id}},
        )
        self.add_function(
            self.list_output_schemas,
            name='list_output_schemas',
            metadata={DYNAMIC_OUTPUT_TOOL_METADATA_KEY: {'kind': 'list', 'capability_id': id}},
        )
        self.add_function(
            self.deactivate_output_schema,
            name='deactivate_output_schema',
            metadata={DYNAMIC_OUTPUT_TOOL_METADATA_KEY: {'kind': 'deactivate', 'capability_id': id}},
        )

    async def author_output_schema(self, name: str, json_schema: dict[str, object]) -> ToolReturn[str]:
        """Author or evolve a structured output schema from JSON Schema.

        The draft schema is lint-checked, compiled into a Pydantic v2 model, validated,
        persisted as `<name>.v<version>.py`, and activated immediately as the single active
        output schema for this run (deactivating any previously active schema, even under a
        different name). Reusing a name creates a new version (`v2`, `v3`, ...) without
        overwriting earlier versions.

        Args:
            name: Identifier for the output schema (letters, digits, underscores, starting with a letter).
            json_schema: JSON Schema object (`"type": "object"`) describing the desired output shape.
        """
        authored = raise_retry(await self._operations.author(name, json_schema))

        record = authored.record
        sections = [
            f'Authored output schema {record.name!r} v{record.version} '
            f'(`{record.class_name}` in `{record.module_file}`, status: `{record.status}`). '
            'This model is now active and will be used by any dynamic output slot on this agent.',
        ]
        if authored.warnings:
            warning_lines = '\n'.join(f'- {warning}' for warning in authored.warnings)
            sections.append(f'Warnings:\n{warning_lines}')
        sections.append(f'Generated Pydantic model:\n```python\n{authored.source.rstrip()}\n```')
        return ToolReturn(
            return_value='\n\n'.join(sections),
            metadata={DYNAMIC_OUTPUT_AUTHORED_RECORD_KEY: record.model_dump(mode='json')},
        )

    async def list_output_schemas(self) -> str:
        """List all authored output schema versions, with their status, class name, and any error."""
        records = await self._operations.list_all()
        if not records:
            return 'No output schemas authored yet.'
        lines: list[str] = []
        for record in records:
            suffix = f' -- ERROR: {record.last_error}' if record.last_error is not None else ''
            lines.append(
                f'- {record.name} v{record.version} [{record.status}] `{record.class_name}` ({record.module_file}){suffix}'
            )
        return '\n'.join(lines)

    async def deactivate_output_schema(self, name: str) -> str:
        """Deactivate this run's active output schema if its name matches `name`.

        Args:
            name: Name of this run's active output schema to deactivate.
        """
        # Run-scoped deactivation executes in `DynamicOutput.after_tool_execute` (reading `args['name']`)
        # so it uses the per-run clone's pinned record even when tools execute in a separate Temporal activity.
        return ''
