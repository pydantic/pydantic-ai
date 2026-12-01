from __future__ import annotations

import json
from dataclasses import replace
from typing import Any

from pydantic_core import SchemaValidator, core_schema

from .._json_schema_validation import json_schema_args_validator, require_jsonschema
from .._run_context import AgentDepsT, RunContext
from ..tools import ToolDefinition
from .abstract import AbstractToolset, SchemaValidatorProt, ToolsetTool

TOOL_SCHEMA_VALIDATOR = SchemaValidator(schema=core_schema.any_schema())


class ExternalToolset(AbstractToolset[AgentDepsT]):
    """A toolset that holds tools whose results will be produced outside of the Pydantic AI agent run in which they were called.

    See [toolset docs](../toolsets.md#external-toolset) for more information.
    """

    tool_defs: list[ToolDefinition]
    validate_args: bool
    """Whether the arguments of each tool call are checked against the tool's `parameters_json_schema`."""
    _id: str | None
    _args_validators: dict[str, SchemaValidator | SchemaValidatorProt]

    def __init__(self, tool_defs: list[ToolDefinition], *, id: str | None = None, validate_args: bool = False):
        """Build a new `ExternalToolset`.

        Args:
            tool_defs: The definitions of the tools the application runs.
            id: An optional unique identifier for this toolset.
            validate_args: Whether to check the arguments of each tool call against the tool's
                `parameters_json_schema`, and send any mismatch back to the model to fix before the call is deferred.
                By default they're only checked to be a JSON object. Needs the `jsonschema` extra, and an invalid
                schema raises a `UserError`. See [validating raw-schema tool arguments](../tools-advanced.md#validate-args).
        """
        if validate_args:
            require_jsonschema('`ExternalToolset(validate_args=True)`')
        self.tool_defs = tool_defs
        self.validate_args = validate_args
        self._id = id
        self._args_validators = {}

    @property
    def id(self) -> str | None:
        return self._id

    async def get_tools(self, ctx: RunContext[AgentDepsT]) -> dict[str, ToolsetTool[AgentDepsT]]:
        return {
            tool_def.name: ToolsetTool(
                toolset=self,
                tool_def=replace(tool_def, kind='external'),
                max_retries=ctx.max_retries if self.validate_args else 0,
                args_validator=self._args_validator(tool_def),
            )
            for tool_def in self.tool_defs
        }

    def _args_validator(self, tool_def: ToolDefinition) -> SchemaValidator | SchemaValidatorProt:
        if not self.validate_args:
            return TOOL_SCHEMA_VALIDATOR
        # Built once per schema, not at every step, as `get_tools` runs for each model request.
        key = f'{tool_def.name}:{json.dumps(tool_def.parameters_json_schema, sort_keys=True)}'
        if (validator := self._args_validators.get(key)) is None:
            validator = self._args_validators[key] = json_schema_args_validator(
                TOOL_SCHEMA_VALIDATOR,
                tool_def.parameters_json_schema,
                tool_name=tool_def.name,
                what='`ExternalToolset(validate_args=True)`',
            )
        return validator

    async def call_tool(
        self, name: str, tool_args: dict[str, Any], ctx: RunContext[AgentDepsT], tool: ToolsetTool[AgentDepsT]
    ) -> Any:
        raise NotImplementedError('External tools cannot be called directly')
