from __future__ import annotations as _annotations

from collections.abc import AsyncGenerator
from contextlib import asynccontextmanager
from dataclasses import KW_ONLY, dataclass, replace
from typing import TYPE_CHECKING, Any, cast

from .. import _mcp, exceptions
from .._run_context import RunContext
from ..messages import InstructionPart, ModelMessage, ModelResponse
from ..profiles import ModelProfile
from ..settings import ModelSettings
from . import (
    Model,
    ModelRequestParameters,
    StreamedResponse,
    _instruction_parts_of,  # pyright: ignore[reportPrivateUsage]
)

if TYPE_CHECKING:
    from mcp import ServerSession
    from mcp.types import ModelPreferences


class MCPSamplingModelSettings(ModelSettings, total=False):
    """Settings used for an MCP Sampling model request."""

    # ALL FIELDS MUST BE `mcp_` PREFIXED SO YOU CAN MERGE THEM WITH OTHER MODELS.

    mcp_model_preferences: ModelPreferences
    """Model preferences to use for MCP Sampling."""


@dataclass
class MCPSamplingModel(Model):
    """A model that uses MCP Sampling.

    [MCP Sampling](https://modelcontextprotocol.io/docs/concepts/sampling)
    allows an MCP server to make requests to a model by calling back to the MCP client that connected to it.

    This model doesn't send function tools or output tools to the client: a request that has them raises
    [`ModelFeatureUnsupportedError`][pydantic_ai.exceptions.ModelFeatureUnsupportedError]. Prior tool calls and
    results in `message_history` are still sent.
    """

    # MCP sampling messages carry text and images; see `_mcp.map_from_pai_messages`.
    _unsupported_file_inputs = frozenset({'document', 'audio', 'video'})

    unsupported_settings = frozenset(
        {
            'citations',
            'extra_body',
            'extra_headers',
            'frequency_penalty',
            'logit_bias',
            'max_retries',
            'parallel_tool_calls',
            'presence_penalty',
            'seed',
            'service_tier',
            'timeout',
            'top_k',
            'top_p',
        }
    )

    session: ServerSession
    """The MCP server session to use for sampling."""

    _: KW_ONLY

    default_max_tokens: int = 16_384
    """Default max tokens to use if not set in [`ModelSettings`][pydantic_ai.settings.ModelSettings.max_tokens].

    Max tokens is a required parameter for MCP Sampling, but optional on
    [`ModelSettings`][pydantic_ai.settings.ModelSettings], so this value is used as fallback.
    """

    def _provider_model_profile(self) -> ModelProfile:
        # `request` doesn't pass tools to `create_message`, so have `prepare_request` raise instead of dropping them.
        return ModelProfile(supports_tools=False)

    async def request(
        self,
        messages: list[ModelMessage],
        model_settings: ModelSettings | None,
        model_request_parameters: ModelRequestParameters,
    ) -> ModelResponse:
        # Read a direct request's instructions from history before `PromptedOutput`'s schema part hides them.
        if model_request_parameters.instruction_parts is None:
            model_request_parameters = replace(
                model_request_parameters, instruction_parts=_instruction_parts_of(messages, model_request_parameters)
            )
        model_settings, model_request_parameters = self.prepare_request(model_settings, model_request_parameters)
        model_settings = cast(MCPSamplingModelSettings, model_settings or {})

        instructions = InstructionPart.join(self._get_instruction_parts(messages, model_request_parameters) or [])
        system_prompt, sampling_messages = _mcp.map_from_pai_messages(messages, instructions=instructions)

        # MCP deprecated sampling (SEP-2577); this model exists to use it.
        result = await self.session.create_message(  # pyright: ignore[reportDeprecated]
            sampling_messages,
            max_tokens=model_settings.get('max_tokens', self.default_max_tokens),
            system_prompt=system_prompt,
            temperature=model_settings.get('temperature'),
            model_preferences=model_settings.get('mcp_model_preferences'),
            stop_sequences=model_settings.get('stop_sequences'),
        )
        if result.role == 'assistant':
            return ModelResponse(
                parts=[_mcp.map_from_sampling_content(result.content)],
                model_name=result.model,
            )
        else:
            raise exceptions.ModelInvalidResponseError(
                self.model_name, f'Unexpected result from MCP sampling, expected "assistant" role, got {result.role}.'
            )

    @asynccontextmanager
    async def request_stream(
        self,
        messages: list[ModelMessage],
        model_settings: ModelSettings | None,
        model_request_parameters: ModelRequestParameters,
        run_context: RunContext[Any] | None = None,
    ) -> AsyncGenerator[StreamedResponse]:
        raise NotImplementedError('MCP Sampling does not support streaming')
        yield

    @property
    def provider(self) -> None:
        return None

    @property
    def model_name(self) -> str:
        """The model name.

        Since the model name isn't known until the request is made, this property always returns `'mcp-sampling'`.
        """
        return 'mcp-sampling'

    @property
    def system(self) -> str:
        """The system / model provider, returns `'MCP'`."""
        return 'MCP'
