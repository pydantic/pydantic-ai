"""Check what each model class does with each request feature against what its profile says.

`models/AGENTS.md` asks a model class to raise on a request feature it can't form, never to drop it silently, and the
`ModelProfile` flags are where a class says what it can form. This module checks both against the wire, with the probes
and cases of `test_model_settings_support.py`: for each feature it sends a minimal request with the feature and the same
request without it, and compares the two payloads.

- **sent:** the payload moved. A fallback that renders the feature as text, such as instructions moved into a user
  message, also moves the payload and counts as sent.
- **raises:** the request raised a deliberate refusal before reaching the wire (see `_is_refusal`); any other
  exception fails the test. A warning counts as dropped.
- **dropped:** the payload didn't move and nothing was raised: the feature was silently ignored.

A feature with a profile flag is expected to be sent when the flag is on and to raise when it's off, so a class states
what it supports by setting the flag, the same way for every class. A file in a user prompt is the one exception: it is
documented to be sent as it is whatever the file-input flag says (`ModelProfile.supports_image_input`,
`tools-advanced.md`), so with the flag off it may be sent or deliberately refused, and only dropping it fails. A feature
without a flag is expected to be sent, and `RAISES_WITHOUT_FLAG` lists the ones that raise with their reasons. Every
`dropped` outcome needs its reason in `DROPPED_BECAUSE`: a documented filter, a deliberate skip, or a tracked gap.

`ToolDefinition.strict` is left out: a provider that drops it is handled by retrying on the invalid arguments, so it
stays best-effort.

This is not a VCR test, and can't be one: a cassette is a frozen recording, so it keeps matching after the code stops
sending a feature, which is the silent drop this file exists to catch. Nothing is recorded either, since every probe
aborts before a response.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Literal

import pytest

from pydantic_ai.exceptions import ModelFeature, ModelFeatureUnsupportedError
from pydantic_ai.messages import (
    BinaryContent,
    CachePoint,
    InstructionPart,
    ModelMessage,
    ModelRequest,
    ModelResponse,
    TextPart,
    ThinkingPart,
)
from pydantic_ai.models import Model, ModelRequestParameters
from pydantic_ai.output import OutputObjectDefinition
from pydantic_ai.profiles import DEFAULT_PROFILE
from pydantic_ai.tools import ToolDefinition

from .test_model_settings_support import CASES, PROBE_TOOL, SNOWFLAKE_WITHOUT_TOOLS, Case, RequestShape

Outcome = Literal['sent', 'dropped', 'raises']

ProfileFlag = Literal[
    'supports_tools',
    'supports_json_schema_output',
    'supports_image_output',
    'supports_image_input',
    'supports_document_input',
    'supports_audio_file_input',
    'supports_video_input',
]

OUTPUT_SCHEMA = {'type': 'object', 'properties': {'answer': {'type': 'string'}}, 'required': ['answer']}

OUTPUT_TOOL = ToolDefinition(name='final_result', description='The final answer.', parameters_json_schema=OUTPUT_SCHEMA)

OUTPUT_OBJECT = OutputObjectDefinition(json_schema=OUTPUT_SCHEMA, name='probe_output', description='The answer.')

BARE = ModelRequestParameters()
"""No tools and text output: the parameters every feature is compared against, unless it changes them itself."""

PDF = BinaryContent(b'%PDF-1.4\n%probe\n', media_type='application/pdf', identifier='probe_pdf')
WAV = BinaryContent(b'RIFF\x24\x00\x00\x00WAVEfmt ', media_type='audio/wav', identifier='probe_wav')
MP4 = BinaryContent(b'\x00\x00\x00\x18ftypmp42probe', media_type='video/mp4', identifier='probe_video')
PNG = BinaryContent(b'\x89PNG\r\n\x1a\nprobe', media_type='image/png', identifier='probe_png')


def _replayed_answer(*, with_thinking: bool) -> Callable[[Model], list[ModelMessage]]:
    """An earlier turn whose answer is replayed, optionally with a signed thinking part from the probed model itself."""

    def history(model: Model) -> list[ModelMessage]:
        parts: list[TextPart | ThinkingPart] = [TextPart('Probe answer.')]
        if with_thinking:
            # OpenRouter replays only a part carrying the reasoning detail type its own responses record.
            details = (
                {'type': 'reasoning.text', 'format': 'unknown', 'index': 0} if model.system == 'openrouter' else None
            )
            parts.insert(
                0,
                ThinkingPart(
                    'Probe thought.',
                    signature='cHJvYmUtc2lnbmF0dXJl',
                    provider_name=model.system,
                    provider_details=details,
                ),
            )
        return [
            ModelRequest.user_text_prompt('Earlier probe.'),
            ModelResponse(parts=parts, model_name=model.model_name, provider_name=model.system),
        ]

    return history


@dataclass(frozen=True)
class Feature:
    """One request feature, as the request that carries it and the same request without it."""

    id: str
    with_feature: RequestShape
    without: RequestShape = RequestShape(parameters=BARE)
    flag: ProfileFlag | None = None
    """The profile flag that says whether the model supports the feature, if there is one."""
    file_input: bool = False
    """Whether the feature is a file in a user prompt, which may be sent or refused when its flag is off."""


NO_TEXT_OUTPUT = RequestShape(parameters=ModelRequestParameters(allow_text_output=False))
"""The request an output definition is compared against: it also disallows text output, which can move the payload by
itself (a forced `tool_choice`), so only the output definition differs."""

PROMPT_PARTS = RequestShape(('probe',), parameters=BARE)
"""The request without a prompt-content feature: the prompt as the same list of parts, so a plain string prompt that an
adapter serializes differently from a list can't make the payload move."""

FEATURES = [
    Feature(
        'function_tools',
        RequestShape(parameters=ModelRequestParameters(function_tools=[PROBE_TOOL])),
        flag='supports_tools',
    ),
    Feature(
        'output_tools',
        RequestShape(
            parameters=ModelRequestParameters(output_mode='tool', output_tools=[OUTPUT_TOOL], allow_text_output=False)
        ),
        NO_TEXT_OUTPUT,
        flag='supports_tools',
    ),
    Feature(
        'native_output',
        RequestShape(
            parameters=ModelRequestParameters(
                output_mode='native', output_object=OUTPUT_OBJECT, allow_text_output=False
            )
        ),
        NO_TEXT_OUTPUT,
        flag='supports_json_schema_output',
    ),
    Feature(
        'prompted_output',
        RequestShape(
            parameters=ModelRequestParameters(
                output_mode='prompted', output_object=OUTPUT_OBJECT, allow_text_output=False
            )
        ),
        NO_TEXT_OUTPUT,
    ),
    Feature(
        'instruction_parts',
        RequestShape(parameters=ModelRequestParameters(instruction_parts=[InstructionPart('Probe instructions.')])),
    ),
    Feature(
        'allow_image_output',
        RequestShape(parameters=ModelRequestParameters(allow_image_output=True)),
        flag='supports_image_output',
    ),
    Feature('cache_point', RequestShape(('probe', CachePoint()), parameters=BARE), PROMPT_PARTS),
    Feature(
        'image_input',
        RequestShape(('probe', PNG), parameters=BARE),
        PROMPT_PARTS,
        flag='supports_image_input',
        file_input=True,
    ),
    Feature(
        'document_input',
        RequestShape(('probe', PDF), parameters=BARE),
        PROMPT_PARTS,
        flag='supports_document_input',
        file_input=True,
    ),
    Feature(
        'audio_input',
        RequestShape(('probe', WAV), parameters=BARE),
        PROMPT_PARTS,
        flag='supports_audio_file_input',
        file_input=True,
    ),
    Feature(
        'video_input',
        RequestShape(('probe', MP4), parameters=BARE),
        PROMPT_PARTS,
        flag='supports_video_input',
        file_input=True,
    ),
    Feature(
        'replayed_signed_thinking',
        RequestShape(history=_replayed_answer(with_thinking=True), parameters=BARE),
        RequestShape(history=_replayed_answer(with_thinking=False), parameters=BARE),
    ),
]

FEATURE_IDS = {feature.id for feature in FEATURES}

MODEL_FEATURES: dict[str, ModelFeature] = {
    'function_tools': 'function_tools',
    'output_tools': 'tool_output',
    'native_output': 'native_output',
    'allow_image_output': 'image_output',
}
"""The probed features `Model.prepare_request` refuses from the profile, by the `ModelFeature` its error names.

A refusal of one of these raises `ModelFeatureUnsupportedError`, so `ModelFallback` can move on to another model.
"""

DECISION_MODELS = frozenset(
    {
        'TypeSafeModel',
        'SystemOneModel',
        'OpenAIDecisionsModel',
        'OpenRouterDecisionsModel',
        'GoogleDecisionsModel',
        'CloudflareDecisionsModel',
    }
)
"""Decision models judge a conversation through one output tool rather than answer it, so these features don't apply."""

EXTRACTION_MODELS = frozenset({'CloudflareClairicModel'})
"""Extraction models answer one native output schema over the input and refuse every request without one, so the
probe's bare request sends nothing and these features don't apply. `test_cloudflare_clairic.py` covers what they refuse."""

FEATURE_CASES = [
    *(case for case in CASES if case.id not in DECISION_MODELS | EXTRACTION_MODELS),
    SNOWFLAKE_WITHOUT_TOOLS,
]

RAISES_WITHOUT_FLAG: dict[tuple[str, str], str] = {}
"""Why each feature without a profile flag that raises is allowed to raise."""

CHAT_IMAGE_OUTPUT_GAP = 'tracked gap: https://github.com/pydantic/pydantic-ai/issues/14790'
CACHE_POINT_HINT = 'documented: "Models that don\'t support caching will filter these out" (`CachePoint`)'
MCP_GAP = 'tracked gap: https://github.com/pydantic/pydantic-ai/issues/8768'

CACHE_POINT_FILTERED = frozenset(
    {
        'OpenAIChatModel',
        'OpenAIResponsesModel',
        'OpenAICodexModel',
        'OpenAIResponsesModel (ChatGPT plan usage)',
        'CerebrasModel',
        'CrusoeModel',
        'DeepSeekChatModel',
        'DeepSeekResponsesModel',
        'GitHubCopilotModel',
        'OllamaModel',
        'OpenRouterModel',
        'SnowflakeModel',
        'ZaiModel',
        'BedrockMantleChatModel',
        'BedrockMantleResponsesModel',
        'GroqModel',
        'MistralModel',
        'CohereModel',
        'HuggingFaceModel',
        'CloudflareChatModel',
        'GoogleInteractionsModel',
        'GoogleModel',
        'MCPSamplingModel',
        'XaiModel',
        'SnowflakeModel (no tools)',
    }
)
"""The cases whose probed model filters out a `CachePoint` instead of sending it."""

DROPPED_BECAUSE: dict[tuple[str, str], str] = {
    **{(case_id, 'cache_point'): CACHE_POINT_HINT for case_id in CACHE_POINT_FILTERED},
    ('GitHubCopilotModel', 'allow_image_output'): CHAT_IMAGE_OUTPUT_GAP,
    ('OpenRouterModel', 'allow_image_output'): CHAT_IMAGE_OUTPUT_GAP,
    ('SnowflakeModel', 'allow_image_output'): CHAT_IMAGE_OUTPUT_GAP,
    ('ClaudeAgentModel', 'cache_point'): (
        'deliberate: Claude Code places its own cache breakpoints, so the transport drops `cache_control` '
        '(`profiles/claude_agent.py`)'
    ),
    ('HuggingFaceModel', 'native_output'): 'tracked gap: https://github.com/pydantic/pydantic-ai/issues/14789',
    ('MCPSamplingModel', 'prompted_output'): f'{MCP_GAP} (rides on `instruction_parts`)',
    ('MCPSamplingModel', 'instruction_parts'): MCP_GAP,
    (
        'MCPSamplingModel',
        'replayed_signed_thinking',
    ): 'deliberate: MCP sampling messages have no thinking content (`_mcp.py`)',
}
"""Why each feature that's silently dropped is allowed to be: a documented filter, a deliberate skip, or a tracked gap."""


async def _outcome(case: Case, feature: Feature) -> tuple[Outcome, bool | None, BaseException | None]:
    """The feature's outcome, the value of its profile flag if it has one, and the error if it raised."""
    without = await case.probe({}, feature.without)
    assert without.payload is not None, f'{case.id} sent nothing for the request without {feature.id}'
    profile = without.observed.profile
    flag = None if feature.flag is None else bool(profile.get(feature.flag, DEFAULT_PROFILE.get(feature.flag)))
    with_feature = await case.probe({}, feature.with_feature)
    if with_feature.payload is None:
        error = with_feature.observed.error
        assert error is not None, f'{case.id} sent nothing for {feature.id} and raised nothing'
        # The suite turns warnings into errors, but outside it a warning lets the request go on without the feature.
        return ('dropped' if isinstance(error, Warning) else 'raises'), flag, error
    return ('dropped' if with_feature.payload == without.payload else 'sent'), flag, None


def _expected(case: Case, feature: Feature, flag: bool | None) -> tuple[str, ...]:
    """The outcomes the profile and the exception tables allow, or why an exception entry is stale."""
    key = (case.id, feature.id)
    if key in DROPPED_BECAUSE:
        return ('dropped',)
    if flag is None:
        return ('raises',) if key in RAISES_WITHOUT_FLAG else ('sent',)
    if flag:
        return ('sent',)
    return ('sent', 'raises') if feature.file_input else ('raises',)


@pytest.mark.parametrize('case', [pytest.param(case, id=case.id, marks=case.marks) for case in FEATURE_CASES])
async def test_request_features_match_the_profile(
    case: Case, allow_model_requests: None, monkeypatch: pytest.MonkeyPatch
):
    """A flagged feature is sent when its flag is on and raises when it's off; an unflagged one is sent.

    A file in a prompt may also be sent when its flag is off.

    Each exception table entry overrides that for its pair, and fails once it's no longer needed.
    """
    # `BedrockProvider` prefers this token to the probe's dummy access keys, so a real one would be signed into the probe.
    monkeypatch.delenv('AWS_BEARER_TOKEN_BEDROCK', raising=False)
    observed = {feature.id: (feature, *await _outcome(case, feature)) for feature in FEATURES}
    outcomes = {feature_id: outcome for feature_id, (_, outcome, _, _) in observed.items()}
    expected = {feature_id: _expected(case, feature, flag) for feature_id, (feature, _, flag, _) in observed.items()}
    assert all(outcomes[feature_id] in allowed for feature_id, allowed in expected.items()), (
        f'{case.id}:\n'
        + '\n'.join(
            f'{feature_id} (`{feature.flag}={flag}`): expected {" or ".join(expected[feature_id])}, got {outcome} {error!r}'
            for feature_id, (feature, outcome, flag, error) in observed.items()
            if outcome not in expected[feature_id]
        )
    )
    wrong_errors = {
        feature_id: repr(error)
        for feature_id, (_, outcome, _, error) in observed.items()
        if outcome == 'raises' and not _is_refusal(feature_id, error)
    }
    assert not wrong_errors, f'{case.id} raises these without a deliberate refusal: {wrong_errors}'


def _is_refusal(feature_id: str, error: BaseException | None) -> bool:
    """Whether `error` is a deliberate refusal rather than a crash.

    For a feature in `MODEL_FEATURES` that's `ModelFeatureUnsupportedError` naming the feature. For any other it's a
    `RuntimeError`: `UserError`, the `NotImplementedError` OpenAI and Anthropic raise for content they can't map, and the
    bare `RuntimeError` Cohere and HuggingFace raise. A `KeyError`, `TypeError`, `ValueError` or `AttributeError` is a
    crash, even where the profile says to refuse.
    """
    if (model_feature := MODEL_FEATURES.get(feature_id)) is not None:
        return isinstance(error, ModelFeatureUnsupportedError) and error.feature == model_feature
    return isinstance(error, RuntimeError)


def test_exceptions_name_known_cases_and_features():
    case_ids = {case.id for case in FEATURE_CASES}
    flagged = {feature.id for feature in FEATURES if feature.flag is not None}
    for table in (DROPPED_BECAUSE, RAISES_WITHOUT_FLAG):
        assert {case for case, _ in table} <= case_ids
        assert {feature for _, feature in table} <= FEATURE_IDS
    assert not {feature for _, feature in RAISES_WITHOUT_FLAG} & flagged
