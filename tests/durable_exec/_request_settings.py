"""A model that records the settings each kind of request it sends got, for the engines' `resolve_model_settings` tests."""

from __future__ import annotations

from pydantic_ai import CompactionPart, ModelMessage, ModelRequest, ModelResponse, TextPart, UsageLimits
from pydantic_ai.models import ModelRequestContext, ModelRequestParameters
from pydantic_ai.models.function import AgentInfo, FunctionModel
from pydantic_ai.profiles import ModelProfile
from pydantic_ai.settings import ModelSettings
from pydantic_ai.usage import RequestUsage

COUNTED = UsageLimits(input_tokens_limit=1000, count_tokens_before_request=True)


def compactable_history() -> list[ModelMessage]:
    return [ModelRequest.user_text_prompt('hi'), ModelResponse(parts=[TextPart('hello')])]


class CountingCompactingModel(FunctionModel):
    """Records `(kind, settings)` in `sent` for each request, token count and native compaction."""

    def __init__(self, sent: list[tuple[str, ModelSettings | None]]) -> None:
        super().__init__(
            self._respond, model_name='counting-compacting', profile=ModelProfile(supports_compaction_on_demand=True)
        )
        self.sent = sent

    def _respond(self, messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        self.sent.append(('request', info.model_settings))
        return ModelResponse(parts=[TextPart('done')], usage=RequestUsage(input_tokens=5, output_tokens=1))

    async def count_tokens(
        self,
        messages: list[ModelMessage],
        model_settings: ModelSettings | None,
        model_request_parameters: ModelRequestParameters,
    ) -> RequestUsage:
        self.sent.append(('count_tokens', model_settings))
        return RequestUsage(input_tokens=5)

    async def compact_messages(
        self, request_context: ModelRequestContext, *, instructions: str | None = None
    ) -> ModelResponse:
        self.sent.append(('compact_messages', request_context.model_settings))
        return ModelResponse(
            parts=[CompactionPart(content='a summary')],
            usage=RequestUsage(input_tokens=5, output_tokens=1),
            model_name=self.model_name,
        )
