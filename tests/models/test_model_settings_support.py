"""Pin each `ModelSettings` field's `Supported by:` list to what the models actually send.

The lists in `pydantic_ai.settings` are the only place a user can learn whether a general setting
reaches a given model, and an unsupported setting is silently dropped rather than rejected — so a
stale list is indistinguishable from a broken provider. This module derives the truth from the wire
and asserts the docstrings match it exactly, in both directions.

Each probe sends one request per field through an injected recorder that captures the outgoing
payload and then fails the call, and compares that payload against a baseline request carrying no
settings at all. A field counts as forwarded when it moves the payload. Diffing the payload rather
than hunting for the value survives wire renames (`stop_sequences` -> `stop`), unit conversions
(Mistral's `timeout` -> `timeout_ms`), enum remapping (`service_tier`), booleans that carry no
distinguishing value of their own (`parallel_tool_calls`), and the `extra_body` merges the
OpenAI-derived models perform.

This is not a VCR test, and can't be one: a cassette is a frozen recording, so it keeps matching after the
code stops sending a field — the very drift this file exists to catch. Nothing is recorded either, since
every probe aborts before a response. For the same reason it doesn't use the `request_capture` fixture:
that records only path, body and headers on a live transport, while `timeout` is observable only in
`Request.extensions` and the probe needs a `MockTransport` to fail the call without a network.

`citations` changes only requests that contain an inline document, a Web Fetch tool or, on Anthropic, a web search
tool, so it is probed with a request carrying a text document (`DOCUMENT_PROMPT`) instead of the plain text request
every other field uses. A model that maps the citations its API returns without being asked ignores the setting
without declaring it (`Case.cites_unasked`); one that never produces citations declares it.

`tool_choice`, `thinking`, and `cache` are excluded and stay hand-maintained, for different reasons:

- `tool_choice` reaches every adapter through `resolve_tool_choice`, and the adapters that cannot
  express a named subset honor it by *filtering the tool list* instead (Cohere, Mistral). A payload
  diff therefore cannot tell "sent `tool_choice`" from "dropped tools", and no single probe value
  stands in for a field whose value space spans a scalar, a list of names, and `ToolOrOutput`.
- `thinking` is gated per model *name*, not per model class: `Model.prepare_request` only forwards it
  when the resolved profile sets `supports_thinking`, and a `thinking_always_enabled` model with no
  effort setting (Mistral's dated magistral ids) supports it while sending nothing at all. "Payload unchanged" is therefore not
  evidence of non-support, which is exactly what this harness reads it as.
- `cache` is excluded for the same reason as `thinking`: it is gated per model name via
  `supports_cache`, and a provider that caches implicitly (OpenAI's automatic caching; Google,
  which warns instead) supports it while sending nothing at all.
- `thinking_summary` is excluded for the same reason too: whether it moves the payload depends on the
  model's reasoning support and on `thinking`, and some classes take only one of its two values
  (OpenAI's Responses API sends `True`, Cerebras and OpenRouter only `False`).

`max_retries` leaves the request it governs unchanged and changes only how many times it is sent, so it
has its own probe at the end of this file, which answers with a retryable error and counts the attempts.

That per-model-name gating bounds this file generally: each class is probed at ONE representative
model, chosen to exercise the class's full capability, so an entry whose support varies by model
carries a parenthetical caveat in the docstring (`Bedrock (Anthropic and Amazon Nova models only)`).
`_parse_bullets` strips those caveats, which is what keeps the equality assertion meaningful.
"""

from __future__ import annotations

import ast
import importlib
import inspect
import itertools
import json
import pkgutil
import re
import textwrap
import types
import warnings
from collections.abc import Awaitable, Callable, Iterable, Sequence
from dataclasses import dataclass, field
from functools import partial
from pathlib import Path
from typing import Any, Protocol, cast

import httpx
import httpx2
import pytest

from pydantic_ai import UnsupportedSettingWarning, models
from pydantic_ai.direct import model_request
from pydantic_ai.messages import BinaryContent, ModelMessage, ModelRequest, UserContent, UserPromptPart
from pydantic_ai.models import Model, ModelRequestParameters
from pydantic_ai.models.cloudflare_decisions import CloudflareDecisionsModel
from pydantic_ai.models.system_one import SystemOneModel
from pydantic_ai.profiles import ModelProfile
from pydantic_ai.providers.cloudflare import CloudflareProvider
from pydantic_ai.providers.system_one import SystemOneProvider
from pydantic_ai.settings import ModelSettings
from pydantic_ai.tools import ToolDefinition

from ..conftest import try_import
from .conftest import anthropic_2023_06_01_client

with try_import() as openai_available:
    from pydantic_ai.models.bedrock_mantle import BedrockMantleChatModel, BedrockMantleResponsesModel
    from pydantic_ai.models.cerebras import CerebrasModel
    from pydantic_ai.models.cloudflare import CloudflareChatModel
    from pydantic_ai.models.crusoe import CrusoeModel
    from pydantic_ai.models.deepseek import DeepSeekChatModel, DeepSeekResponsesModel
    from pydantic_ai.models.github_copilot import GitHubCopilotModel
    from pydantic_ai.models.ollama import OllamaModel
    from pydantic_ai.models.openai import OpenAIChatModel, OpenAIResponsesModel
    from pydantic_ai.models.openai_codex import OpenAICodexModel
    from pydantic_ai.models.openai_decisions import OpenAIDecisionsModel
    from pydantic_ai.models.openrouter import OpenRouterModel
    from pydantic_ai.models.openrouter_decisions import OpenRouterDecisionsModel
    from pydantic_ai.models.snowflake import SnowflakeModel
    from pydantic_ai.models.zai import ZaiModel
    from pydantic_ai.providers.bedrock_mantle import BedrockMantleProvider
    from pydantic_ai.providers.cerebras import CerebrasProvider
    from pydantic_ai.providers.crusoe import CrusoeProvider
    from pydantic_ai.providers.deepseek import DeepSeekProvider
    from pydantic_ai.providers.github_copilot import GitHubCopilotProvider
    from pydantic_ai.providers.ollama import OllamaProvider
    from pydantic_ai.providers.openai import OpenAIProvider
    from pydantic_ai.providers.openai_chatgpt import OpenAIChatGPTCredentials, OpenAIChatGPTProvider
    from pydantic_ai.providers.openai_codex import OpenAICodexCredentials, OpenAICodexProvider
    from pydantic_ai.providers.openrouter import OpenRouterProvider
    from pydantic_ai.providers.snowflake import SnowflakeProvider
    from pydantic_ai.providers.zai import ZaiProvider

with try_import() as anthropic_available:
    from anthropic import AsyncAnthropicBedrock, AsyncAnthropicVertex

    from pydantic_ai.models.anthropic import AnthropicModel
    from pydantic_ai.providers.anthropic import AnthropicProvider

with try_import() as claude_agent_available:
    from pydantic_ai.models.claude_agent import ClaudeAgentModel
    from pydantic_ai.providers.claude_agent import ClaudeAgentProvider

    from .claude_code_fake import FakeClaudeCode, FakeResponse

with try_import() as google_available:
    from google.genai.types import HttpRetryOptions

    from pydantic_ai.models.google import GoogleModel
    from pydantic_ai.models.google_decisions import GoogleDecisionsModel
    from pydantic_ai.models.google_interactions import GoogleInteractionsModel
    from pydantic_ai.providers.google import GoogleProvider
    from pydantic_ai.providers.google_cloud import GoogleCloudProvider

with try_import() as groq_available:
    from pydantic_ai.models.groq import GroqModel
    from pydantic_ai.providers.groq import GroqProvider

with try_import() as mistral_available:
    from mistralai.client import Mistral
    from mistralai.client.utils import BackoffStrategy, RetryConfig as MistralRetryConfig

    from pydantic_ai.models.mistral import MistralModel
    from pydantic_ai.providers.mistral import MistralProvider

with try_import() as cohere_available:
    from pydantic_ai.models.cohere import CohereModel
    from pydantic_ai.providers.cohere import CohereProvider

with try_import() as bedrock_available:
    from pydantic_ai.models.bedrock import BedrockConverseModel
    from pydantic_ai.providers.bedrock import BedrockProvider

with try_import() as huggingface_available:
    from huggingface_hub import AsyncInferenceClient

    from pydantic_ai.models.huggingface import HuggingFaceModel
    from pydantic_ai.providers.huggingface import HuggingFaceProvider

    from .test_huggingface import MockHuggingFace

with try_import() as xai_available:
    from xai_sdk import AsyncClient as AsyncXaiClient

    from pydantic_ai.models.xai import XaiModel
    from pydantic_ai.providers.xai import XaiProvider

    from .mock_xai import MockXai

with try_import() as mcp_available:
    from mcp import ServerSession

    from pydantic_ai.models.mcp_sampling import MCPSamplingModel

with try_import() as typesafe_available:
    from pydantic_ai.models.typesafe import TypeSafeModel
    from pydantic_ai.providers.typesafe import TypeSafeProvider


WARNED_SETTINGS = frozenset(
    {'timeout', 'max_retries', 'stop_sequences', 'parallel_tool_calls', 'extra_headers', 'extra_body'}
)
"""The settings a model warns with `UnsupportedSettingWarning` about ignoring, rather than ignoring silently."""

HAND_MAINTAINED = frozenset({'tool_choice', 'thinking', 'thinking_summary', 'cache'})
"""Fields a payload diff cannot adjudicate; see the module docstring."""

FRAMEWORK_ENFORCED = frozenset({'request_timeout', 'first_event_timeout', 'framing_announcement'})
"""Fields Pydantic AI applies itself for every model, so no model sends them or declares that it ignores them."""

ATTEMPT_COUNTED = frozenset({'max_retries'})
"""Fields that change how many times a request is sent rather than what it carries; see `RETRY_CASES`."""

PROBE_VALUES: dict[str, tuple[object, ...]] = {
    # Below the maximum output of every probed model, which a larger `max_tokens` is lowered to.
    'max_tokens': (12345,),
    'temperature': (0.123456,),
    'top_p': (0.234567,),
    'top_k': (4242,),
    'timeout': (987.654,),
    'request_timeout': (876.543,),
    'first_event_timeout': (765.432,),
    'framing_announcement': ('always', 'never'),
    'parallel_tool_calls': (False, True),
    'seed': (424242,),
    'presence_penalty': (0.345678,),
    'frequency_penalty': (0.456789,),
    'logit_bias': ({'424243': 7},),
    'stop_sequences': (['__probe_stop__'],),
    'extra_headers': ({'x-probe-sentinel': 'probe'},),
    'service_tier': ('auto', 'default', 'flex', 'priority'),
    'extra_body': ({'probe_sentinel': 'probe'},),
}
"""Values to try per field; the field is forwarded when any one of them moves the payload.

Several values are needed where one alone is legitimately dropped: every `service_tier` value is
omitted by some model (Anthropic omits `'flex'` and `'priority'`, Bedrock and Google omit `'auto'`),
and `parallel_tool_calls` is a bare boolean whose two values are each a plausible default.
"""

PROBE_TOOL = ToolDefinition(
    name='probe_tool', description='Probe tool.', parameters_json_schema={'type': 'object', 'properties': {}}
)
"""OpenAI and Groq only send `parallel_tool_calls` when the request carries tools."""

PROBE_KEY = 'probe-key'

ProbePrompt = str | Sequence[UserContent]

PROBE_PROMPT: ProbePrompt = 'probe'
"""The plain text prompt every field but those in `DOCUMENT_PROBE_VALUES` is probed with."""

DOCUMENT_PROMPT: ProbePrompt = (
    'probe',
    BinaryContent(b'Probe document.', media_type='text/plain', identifier='probe_document'),
)
"""The prompt `citations` is probed with: Anthropic and Bedrock only change a request that has a document to cite."""


def _no_history(model: Model) -> list[ModelMessage]:
    return []


@dataclass(frozen=True)
class RequestShape:
    """What a probe request carries besides its settings."""

    prompt: ProbePrompt = PROBE_PROMPT
    """The content of the final user prompt."""
    history: Callable[[Model], list[ModelMessage]] = _no_history
    """The messages before the final prompt, built for the probed model so a replayed part can name its provider."""
    parameters: ModelRequestParameters | None = None
    """The request parameters, or `None` for the probe's own: `PROBE_TOOL`, or a decision model's output tool."""


PLAIN_REQUEST = RequestShape()
"""The one plain text request every field but those in `DOCUMENT_PROBE_VALUES` is probed with."""

DOCUMENT_REQUEST = RequestShape(DOCUMENT_PROMPT)
"""The request `citations` is probed with."""

DOCUMENT_PROBE_VALUES: dict[str, tuple[object, ...]] = {'citations': (True,)}
"""Like `PROBE_VALUES`, for the fields probed with `DOCUMENT_PROMPT` instead of `PROBE_PROMPT`."""


def _field_docstrings() -> dict[str, str]:
    """Each field's docstring, parsed once from the `ModelSettings` source.

    A `TypedDict` field's docstring is a bare string expression that Python discards at import
    time, leaving nothing to introspect at runtime, so the source is parsed to recover it.
    """
    class_def = ast.parse(textwrap.dedent(inspect.getsource(ModelSettings))).body[0]
    assert isinstance(class_def, ast.ClassDef)

    docstrings: dict[str, str] = {}
    field_name: str | None = None
    for node in class_def.body:
        if isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name):
            field_name = node.target.id
        elif (
            field_name is not None
            and isinstance(node, ast.Expr)
            and isinstance(node.value, ast.Constant)
            and isinstance(node.value.value, str)
        ):
            docstrings[field_name] = node.value.value
            field_name = None
    return docstrings


def parse_supported_by_lists() -> dict[str, list[str]]:
    """Read every `Supported by:` list out of the `ModelSettings` field docstrings."""
    return {field: _parse_bullets(doc) for field, doc in _field_docstrings().items()}


def parse_caveats() -> dict[str, list[str]]:
    """Every parenthetical caveat in a `Supported by:` list, keyed by the field it sits on."""
    caveats: dict[str, list[str]] = {}
    for field_name, block in _supported_by_blocks().items():
        caveats[field_name] = [
            stripped[2:].split(' (', 1)[1]
            for line in block.splitlines()
            if (stripped := line.strip()).startswith('* ') and ' (' in stripped
        ]
    return caveats


def _parse_bullets(docstring: str) -> list[str]:
    """Take the model names out of a `Supported by:` block, dropping any parenthetical caveat.

    Only the first paragraph after the heading is the list: a caveat long enough to wrap continues
    its bullet on the next line, and a blank line ends the list rather than a note that follows it.
    """
    block = _supported_by_block(docstring)
    return [
        stripped[2:].split(' (')[0].strip()
        for line in block.splitlines()
        if (stripped := line.strip()).startswith('* ')
    ]


def _supported_by_block(docstring: str) -> str:
    """The bullet paragraph after the heading — a blank line ends it, so a trailing note is excluded."""
    _, _, tail = docstring.partition('Supported by:')
    block, _, _ = tail.strip('\n').partition('\n\n')
    return block


def _supported_by_blocks() -> dict[str, str]:
    """Each field's bullet paragraph, parsed once from the `ModelSettings` source."""
    return {field: _supported_by_block(doc) for field, doc in _field_docstrings().items()}


class ProbeAborted(Exception):
    """Raised once the payload is recorded, to stop short of an actual request."""


def canonical(payload: dict[str, object]) -> str:
    """One order-independent string per request, so baseline and probe compare by value."""
    return json.dumps(payload, sort_keys=True, default=repr)


@dataclass
class Recorder:
    """Collects one canonical string per outgoing request, for baseline-vs-probe comparison."""

    payloads: list[str] = field(default_factory=list[str])

    def record(self, payload: dict[str, object]) -> None:
        self.payloads.append(canonical(payload))

    @property
    def first(self) -> str | None:
        return self.payloads[0] if self.payloads else None


@dataclass(frozen=True)
class Observed:
    """What a probed model says about the settings it ignores, next to what its wire shows."""

    unsupported: frozenset[str]
    """The settings the model declares it ignores."""
    warned: frozenset[str]
    """The settings an `UnsupportedSettingWarning` named while the request was made."""
    error: Exception | None
    """The exception the request ended with: a probe's own abort or error response, or an error raised before it."""
    profile: ModelProfile
    """The profile of the probed model, so a check can compare what the profile claims with what the wire shows."""
    warning_messages: tuple[str, ...]
    """Every warning message recorded while the request was made.

    Warnings other than `UnsupportedSettingWarning` are recorded only when the caller's filters let them through: the
    suite's `error` filter makes one abort the request instead.
    """


@dataclass(frozen=True)
class ProbeResult:
    payload: str | None
    """The canonical payload the model sent, or `None` when it sent nothing."""
    observed: Observed


_WARNED_SETTING = re.compile(r'^The `(\w+)` setting is not supported')


async def _observe(model: Model, request: Awaitable[object]) -> Observed:
    """Await `request`, swallowing its inevitable failure, and record the warnings it emits.

    Recording `UnsupportedSettingWarning`s instead of letting the suite's `filterwarnings = error` raise them lets the
    request still reach the wire, so a probe sees both what the model sends and what it warns about.
    """
    error: Exception | None = None
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always', UnsupportedSettingWarning)
        try:
            await request
        except Exception as e:
            error = e
    warned = {
        match.group(1)
        for warning in caught
        if issubclass(warning.category, UnsupportedSettingWarning)
        and (match := _WARNED_SETTING.match(str(warning.message)))
    }
    return Observed(
        unsupported=model._unsupported_settings(),  # pyright: ignore[reportPrivateUsage]
        warned=frozenset(warned),
        error=error,
        profile=model.profile,
        warning_messages=tuple(str(warning.message) for warning in caught),
    )


async def run_probe_request(model: Model, settings: ModelSettings, shape: RequestShape = PLAIN_REQUEST) -> Observed:
    """Make the one request the recorder is there to capture, swallowing its inevitable failure."""
    return await _observe(
        model,
        model_request(
            model,
            [*shape.history(model), ModelRequest(parts=[UserPromptPart(shape.prompt)])],
            model_settings=settings,
            model_request_parameters=shape.parameters or ModelRequestParameters(function_tools=[PROBE_TOOL]),
        ),
    )


HTTP_VOLATILE = frozenset(
    {
        'authorization',
        'x-api-key',
        'x-goog-api-key',
        'content-length',
        'user-agent',
        'x-stainless-retry-count',
        # W3C trace context carries a fresh trace and span id on every request, so leaving these in
        # makes each probe differ from the baseline and every setting look forwarded.
        'traceparent',
        'tracestate',
    }
)
BEDROCK_VOLATILE = HTTP_VOLATILE | {
    'x-amz-date',
    'x-amz-content-sha256',
    # botocore stamps a fresh UUID and an attempt counter on every request; left in, they make each
    # probe differ from the baseline and every field look forwarded.
    'amz-sdk-invocation-id',
    'amz-sdk-request',
}


class Probe(Protocol):
    """Takes the settings and request shape to probe with, returns the canonical payload the model sent (or `None`)
    and what it declared."""

    def __call__(self, settings: ModelSettings, shape: RequestShape = PLAIN_REQUEST, /) -> Awaitable[ProbeResult]: ...


def _request_payload(
    content: bytes, headers: Iterable[tuple[str, str]], timeout_extension: object
) -> dict[str, object]:
    """What one outgoing request contributes to the diff, read the same way for either client family.

    Body alone is not enough: `timeout` rides in `Request.extensions` and `extra_headers` in the
    headers, so neither would ever show up in a body-only diff.
    """
    # A `Timeout` rides in `extensions`, which is where `ModelSettings['timeout']` is observable at
    # all. Pull only the four numbers out: the mapping can also hold objects whose `repr` carries a
    # memory address, which would make every probe differ from the baseline and so make every field
    # look forwarded.
    timeout: str | None = (
        f'{sorted(timeout_extension.items())}'  # pyright: ignore[reportUnknownArgumentType]
        if isinstance(timeout_extension, dict)
        else None
    )
    return {
        # Parsed, so an SDK's key ordering can't read as a difference. Every model class probed
        # through this path posts JSON, so a decode error here is a real surprise.
        'body': json.loads(content),
        'headers': sorted(f'{k}:{v}' for k, v in headers if k not in HTTP_VOLATILE),
        'timeout': timeout,
    }


def http_probe(build: Callable[[httpx2.AsyncClient], Model]) -> Probe:
    """Probe any model whose provider takes the preferred HTTPX2 `http_client`, recording the whole request."""

    async def probe(settings: ModelSettings, shape: RequestShape = PLAIN_REQUEST) -> ProbeResult:
        recorder = Recorder()

        def handle(request: httpx2.Request) -> httpx2.Response:
            request.read()
            recorder.record(
                _request_payload(request.content, request.headers.items(), request.extensions.get('timeout'))
            )
            return httpx2.Response(400, json={'error': {'message': 'probe', 'type': 'probe'}})

        client = httpx2.AsyncClient(transport=httpx2.MockTransport(handle))
        try:
            observed = await run_probe_request(build(client), settings, shape)
        finally:
            await client.aclose()
        return ProbeResult(recorder.first, observed)

    return probe


async def claude_agent_probe(settings: ModelSettings, shape: RequestShape = PLAIN_REQUEST) -> ProbeResult:
    """Probe `ClaudeAgentModel` by what reaches Claude Code: the options its session starts with and the frames it's
    sent. Its Messages API request never leaves the process, and the transport keeps only what Claude Code takes, so
    a diff of the HTTP body would credit it with settings it drops."""
    fake = FakeClaudeCode([FakeResponse(error='invalid_request')])
    provider = ClaudeAgentProvider()
    provider._sessions.transport_factory = fake  # pyright: ignore[reportPrivateUsage]
    observed = await run_probe_request(ClaudeAgentModel('claude-sonnet-4-5', provider=provider), settings, shape)
    recorder = Recorder()
    for session in fake.sessions:
        options = session.options
        recorder.record(
            {
                'model': options.model,
                # The prompt file's path is random per session: record what Claude Code read from it.
                'system_prompt': session.system_prompt,
                'thinking': options.thinking,
                'effort': options.effort,
                'env': options.env,
                # Function and output tools reach Claude Code only as the tools Pydantic AI's MCP server lists, and
                # native output only as the session's output format. The server and hooks hold callables, whose
                # `repr` would differ on every probe, so the tool names stand in for them.
                'tool_names': session.tool_names,
                'tools': options.tools,
                'allowed_tools': options.allowed_tools,
                'disallowed_tools': options.disallowed_tools,
                'output_format': options.output_format,
                'frames': session.frames,
            }
        )
    return ProbeResult(recorder.first, observed)


def legacy_http_probe(build: Callable[[httpx.AsyncClient], Model]) -> Probe:
    """Probe a model whose SDK still rejects HTTPX2, so its provider takes a legacy `httpx.AsyncClient`.

    For these providers a legacy client is the supported input rather than a deprecated one, so none of
    the migration warnings the migrated providers raise applies here.
    """

    async def probe(settings: ModelSettings, shape: RequestShape = PLAIN_REQUEST) -> ProbeResult:
        recorder = Recorder()

        def handle(request: httpx.Request) -> httpx.Response:
            request.read()
            recorder.record(
                _request_payload(request.content, request.headers.items(), request.extensions.get('timeout'))
            )
            return httpx.Response(400, json={'error': {'message': 'probe', 'type': 'probe'}})

        client = httpx.AsyncClient(transport=httpx.MockTransport(handle))
        try:
            observed = await run_probe_request(build(client), settings, shape)
        finally:
            await client.aclose()
        return ProbeResult(recorder.first, observed)

    return probe


@pytest.fixture(autouse=True)
def no_bedrock_bearer_token(monkeypatch: pytest.MonkeyPatch) -> None:
    """`BedrockProvider` prefers this token to the probe's dummy access keys, so a real one would be signed into the probe."""
    monkeypatch.delenv('AWS_BEARER_TOKEN_BEDROCK', raising=False)


def botocore_probe(build: Callable[[], BedrockConverseModel]) -> Probe:
    """Probe Bedrock through botocore's `before-send` event — there is no httpx client to inject."""

    async def probe(settings: ModelSettings, shape: RequestShape = PLAIN_REQUEST) -> ProbeResult:
        recorder = Recorder()
        model = build()

        def handle(request: Any, **_: Any) -> None:
            body = request.body
            recorder.record(
                {
                    'body': body.decode('utf8', 'replace') if isinstance(body, bytes) else str(body),
                    'headers': sorted(
                        f'{k}:{v}' for k, v in request.headers.items() if k.lower() not in BEDROCK_VOLATILE
                    ),
                }
            )
            raise ProbeAborted

        for operation in ('Converse', 'ConverseStream'):
            model.client.meta.events.register_last(f'before-send.bedrock-runtime.{operation}', handle)
        observed = await run_probe_request(model, settings, shape)
        return ProbeResult(recorder.first, observed)

    return probe


bedrock_probe = botocore_probe(
    lambda: BedrockConverseModel(
        'anthropic.claude-sonnet-4-5-20250929-v1:0',
        provider=BedrockProvider(aws_access_key_id=PROBE_KEY, aws_secret_access_key=PROBE_KEY, region_name='us-east-1'),
    )
)


async def huggingface_probe(settings: ModelSettings, shape: RequestShape = PLAIN_REQUEST) -> ProbeResult:
    """Probe HuggingFace at the SDK call — its provider rejects `http_client` outright."""
    recorder = MockHuggingFace(completions=[ProbeAborted()])
    # A Qwen 3.5 id, whose profile sets `supports_json_schema_output`, so `test_request_feature_support.py` sees what HF
    # does with native output. The settings checks here run against this profile too.
    model = HuggingFaceModel(
        'Qwen/Qwen3.5-397B-A17B',
        provider=HuggingFaceProvider(api_key=PROBE_KEY, hf_client=cast(AsyncInferenceClient, recorder)),
    )
    observed = await run_probe_request(model, settings, shape)
    return ProbeResult(
        canonical(recorder.chat_completion_kwargs[0]) if recorder.chat_completion_kwargs else None, observed
    )


def xai_sdk_probe(build: Callable[[AsyncXaiClient], Model]) -> Probe:
    """Probe xAI at the SDK call — its transport is gRPC, so there is no HTTP request to read."""

    async def probe(settings: ModelSettings, shape: RequestShape = PLAIN_REQUEST) -> ProbeResult:
        recorder = MockXai(responses=[ProbeAborted()])
        observed = await run_probe_request(build(cast(AsyncXaiClient, recorder)), settings, shape)
        return ProbeResult(canonical(recorder.chat_create_kwargs[0]) if recorder.chat_create_kwargs else None, observed)

    return probe


# Grok 4.20's non-reasoning models are the only ones that accept `stop_sequences`.
xai_probe = xai_sdk_probe(lambda client: XaiModel('grok-4.20-non-reasoning', provider=XaiProvider(xai_client=client)))


async def mcp_sampling_probe(settings: ModelSettings, shape: RequestShape = PLAIN_REQUEST) -> ProbeResult:
    """Probe MCP sampling at the session call — the payload is an MCP message, not an HTTP request.

    `MCPSamplingModel` raises on function tools before it sends anything, so the payload comes from a request without
    tools, and the warnings from the request with one, since `parallel_tool_calls` only warns when there are function tools.
    """
    recorder = Recorder()

    class _Session:
        async def create_message(self, messages: Any, **kwargs: Any) -> Any:
            recorder.record({'messages': messages, **kwargs})
            raise ProbeAborted

    model = MCPSamplingModel(session=cast(ServerSession, _Session()))
    await _observe(
        model,
        model_request(
            model,
            [*shape.history(model), ModelRequest(parts=[UserPromptPart(shape.prompt)])],
            model_settings=settings,
            model_request_parameters=shape.parameters,
        ),
    )
    observed = await run_probe_request(model, settings, shape)
    return ProbeResult(recorder.first, observed)


def decision_probe(build: Callable[[httpx2.AsyncClient], Model]) -> Probe:
    """Probe a decision model with the one request shape it accepts.

    A decision model answers an output tool and refuses function tools before any request is sent, so the shared
    `run_probe_request`, which carries `PROBE_TOOL` and no output tool, would never reach the wire.
    """

    async def probe(settings: ModelSettings, shape: RequestShape = PLAIN_REQUEST) -> ProbeResult:
        recorder = Recorder()

        def handle(request: httpx2.Request) -> httpx2.Response:
            request.read()
            recorder.record(
                _request_payload(request.content, request.headers.items(), request.extensions.get('timeout'))
            )
            return httpx2.Response(400, json={'error': {'message': 'probe', 'type': 'probe'}})

        client = httpx2.AsyncClient(transport=httpx2.MockTransport(handle))
        try:
            observed = await run_decision_probe_request(build(client), settings, shape)
        finally:
            await client.aclose()
        return ProbeResult(recorder.first, observed)

    return probe


async def run_decision_probe_request(
    model: Model, settings: ModelSettings, shape: RequestShape = PLAIN_REQUEST
) -> Observed:
    """Make a decision model's one request, swallowing its inevitable failure like `run_probe_request`."""
    output_tool = ToolDefinition(
        name='final_result', parameters_json_schema={'type': 'object', 'properties': {'ok': {'type': 'boolean'}}}
    )
    return await _observe(
        model,
        model_request(
            model,
            [*shape.history(model), ModelRequest(parts=[UserPromptPart(shape.prompt)])],
            model_settings=settings,
            model_request_parameters=shape.parameters
            or ModelRequestParameters(output_mode='tool', output_tools=[output_tool], allow_text_output=False),
        ),
    )


def _needs(available: Callable[[], bool], package: str) -> tuple[pytest.MarkDecorator, ...]:
    """Skip a case when its optional SDK isn't installed.

    `try_import` yields a callable, so the flag must be *called*: `not available` would be
    `not <function>`, i.e. always `False`, leaving the case to fail with a `NameError` on the CI
    matrix jobs that don't install the SDK instead of skipping.
    """
    return (pytest.mark.skipif(not available(), reason=f'{package} not installed'),)


@dataclass(frozen=True)
class Case:
    """One Model class, the `Supported by:` names that cover it, and how to probe it."""

    id: str
    names: tuple[str, ...]
    probe: Probe
    marks: tuple[pytest.MarkDecorator, ...] = ()
    holds_without_sending: frozenset[str] = frozenset()
    """Settings the model doesn't send but doesn't declare it ignores either, because its output can't break them."""
    cites_unasked: bool = False
    """Whether the model maps the citations its API returns without being asked, so it ignores `citations` without
    declaring it: `settings.py` says "Providers that always cite ignore this setting"."""
    takes_documents: bool = True
    """Whether the model can send `DOCUMENT_REQUEST`; one that can't is probed for `citations` with `PLAIN_REQUEST`."""


def _openai_chat(client: httpx2.AsyncClient) -> Model:
    return OpenAIChatModel('gpt-4o', provider=OpenAIProvider(api_key=PROBE_KEY, http_client=client))


def _openai_responses(client: httpx2.AsyncClient) -> Model:
    return OpenAIResponsesModel('gpt-4o', provider=OpenAIProvider(api_key=PROBE_KEY, http_client=client))


def _openai_chatgpt(client: httpx2.AsyncClient) -> Model:
    return OpenAIResponsesModel(
        'gpt-6.1-sol',
        provider=OpenAIChatGPTProvider(
            credentials=OpenAIChatGPTCredentials(
                client_id='probe', access_token=PROBE_KEY, refresh_token=PROBE_KEY, scope='chatgpt.tokens.use.direct'
            ),
            http_client=client,
        ),
    )


def _openai_codex(client: httpx2.AsyncClient) -> Model:
    return OpenAICodexModel(
        'gpt-5.6-luna',
        provider=OpenAICodexProvider(
            credentials=OpenAICodexCredentials(access_token=PROBE_KEY, refresh_token=PROBE_KEY, account_id='probe'),
            http_client=client,
        ),
    )


def _cerebras(client: httpx2.AsyncClient) -> Model:
    return CerebrasModel('llama3.1-8b', provider=CerebrasProvider(api_key=PROBE_KEY, http_client=client))


def _crusoe(client: httpx2.AsyncClient) -> Model:
    return CrusoeModel('openai/gpt-oss-120b', provider=CrusoeProvider(api_key=PROBE_KEY, http_client=client))


def _deepseek_chat(client: httpx2.AsyncClient) -> Model:
    # `deepseek-chat` doesn't think by default, so the sampling settings aren't dropped for reasoning.
    return DeepSeekChatModel('deepseek-chat', provider=DeepSeekProvider(api_key=PROBE_KEY, http_client=client))


def _deepseek_responses(client: httpx2.AsyncClient) -> Model:
    # `deepseek-chat`, for the same reason as `_deepseek_chat`.
    return DeepSeekResponsesModel('deepseek-chat', provider=DeepSeekProvider(api_key=PROBE_KEY, http_client=client))


def _github_copilot(client: httpx2.AsyncClient) -> Model:
    # A GPT id: the Anthropic ids that reject sampling settings drop `temperature`/`top_p` before the wire.
    return GitHubCopilotModel('gpt-5.4', provider=GitHubCopilotProvider(api_key=PROBE_KEY, http_client=client))


def _ollama(client: httpx2.AsyncClient) -> Model:
    return OllamaModel(
        'llama3.2', provider=OllamaProvider(base_url='http://probe/v1', api_key=PROBE_KEY, http_client=client)
    )


def _openrouter(client: httpx2.AsyncClient) -> Model:
    return OpenRouterModel('openai/gpt-4o', provider=OpenRouterProvider(api_key=PROBE_KEY, http_client=client))


def _snowflake(client: httpx2.AsyncClient) -> Model:
    return SnowflakeModel(
        'openai-gpt-4.1', provider=SnowflakeProvider(account='probe', token=PROBE_KEY, http_client=client)
    )


def _snowflake_without_tools(client: httpx2.AsyncClient) -> Model:
    """A Cortex model family whose profile turns `supports_tools` off, which `SnowflakeProvider.model_profile` does for
    every id that isn't an OpenAI or Claude one."""
    return SnowflakeModel(
        'llama3.1-70b', provider=SnowflakeProvider(account='probe', token=PROBE_KEY, http_client=client)
    )


def _zai(client: httpx2.AsyncClient) -> Model:
    return ZaiModel('glm-4.6', provider=ZaiProvider(api_key=PROBE_KEY, http_client=client))


def _bedrock_mantle_chat(client: httpx2.AsyncClient) -> Model:
    # `gpt-oss-safeguard-*` are the only Mantle models served on the Chat Completions interface.
    return BedrockMantleChatModel(
        'openai.gpt-oss-safeguard-20b',
        provider=BedrockMantleProvider(api_key=PROBE_KEY, region_name='us-east-1', http_client=client),
    )


def _bedrock_mantle_responses(client: httpx2.AsyncClient) -> Model:
    # GPT-5.4 keeps reasoning off by default, so sampling params are not dropped before the wire.
    return BedrockMantleResponsesModel(
        'openai.gpt-5.4',
        provider=BedrockMantleProvider(api_key=PROBE_KEY, region_name='us-east-1', http_client=client),
    )


def _anthropic(client: httpx2.AsyncClient) -> Model:
    provider = AnthropicProvider(anthropic_client=anthropic_2023_06_01_client(PROBE_KEY, client))
    return AnthropicModel('claude-sonnet-4-5', provider=provider)


def _groq(client: httpx.AsyncClient) -> Model:
    return GroqModel('llama-3.3-70b-versatile', provider=GroqProvider(api_key=PROBE_KEY, http_client=client))


def _mistral(client: httpx2.AsyncClient) -> Model:
    return MistralModel('mistral-large-latest', provider=MistralProvider(api_key=PROBE_KEY, http_client=client))


def _cohere(client: httpx.AsyncClient) -> Model:
    return CohereModel('command-r-plus', provider=CohereProvider(api_key=PROBE_KEY, http_client=client))


def _google(client: httpx2.AsyncClient) -> Model:
    # Google Cloud, since the Gemini API rejects `presence_penalty` and `frequency_penalty` for every model.
    return GoogleModel('gemini-2.5-flash', provider=GoogleCloudProvider(api_key=PROBE_KEY, http_client=client))


def _google_decisions(client: httpx2.AsyncClient) -> Model:
    return GoogleDecisionsModel('gemini-decision-1', provider=GoogleProvider(api_key=PROBE_KEY, http_client=client))


def _google_interactions(client: httpx2.AsyncClient) -> Model:
    return GoogleInteractionsModel('gemini-3.8-flash', provider=GoogleProvider(api_key=PROBE_KEY, http_client=client))


def _typesafe(client: httpx2.AsyncClient) -> Model:
    return TypeSafeModel('jev-latest', provider=TypeSafeProvider(api_key=PROBE_KEY, http_client=client))


def _system_one(client: httpx2.AsyncClient) -> Model:
    return SystemOneModel(
        'clm-latest', provider=SystemOneProvider(base_url='http://localhost:8700', http_client=client)
    )


def _cloudflare(client: httpx2.AsyncClient) -> Model:
    return CloudflareDecisionsModel(
        '@cf/cloudflare/clef-flash',
        provider=CloudflareProvider(api_key=PROBE_KEY, account_id='probe-account', http_client=client),
    )


def _cloudflare_chat(client: httpx2.AsyncClient) -> Model:
    return CloudflareChatModel(
        '@cf/meta/llama-4-scout-17b-16e-instruct',
        provider=CloudflareProvider(api_key=PROBE_KEY, account_id='probe-account', http_client=client),
    )


def _openai_decisions(client: httpx2.AsyncClient) -> Model:
    return OpenAIDecisionsModel('gpt-6-luna', provider=OpenAIProvider(api_key=PROBE_KEY, http_client=client))


def _openrouter_decisions(client: httpx2.AsyncClient) -> Model:
    return OpenRouterDecisionsModel('liquid/d1.2', provider=OpenRouterProvider(api_key=PROBE_KEY, http_client=client))


DECISION_HOLDS_WITHOUT_SENDING = frozenset({'max_tokens', 'stop_sequences', 'parallel_tool_calls'})
"""A decision model writes no text and makes at most one tool call, so these hold whether or not they're sent."""

CASES = [
    Case(
        'OpenAIChatModel',
        ('OpenAI', 'OpenAI Chat Completions'),
        http_probe(_openai_chat),
        _needs(openai_available, 'openai'),
        cites_unasked=True,
    ),
    Case(
        'OpenAIResponsesModel',
        ('OpenAI',),
        http_probe(_openai_responses),
        _needs(openai_available, 'openai'),
        cites_unasked=True,
    ),
    Case('ClaudeAgentModel', ('Claude Agent',), claude_agent_probe, _needs(claude_agent_available, 'claude-agent-sdk')),
    # `temperature`/`top_p` provoke the reasoning-model sampling warning, which the suite's
    # `filterwarnings = error` would otherwise turn into a request that never sends.
    Case(
        'OpenAICodexModel',
        ('OpenAI Codex',),
        http_probe(_openai_codex),
        _needs(openai_available, 'openai') + (pytest.mark.filterwarnings('ignore:Sampling parameters.*:UserWarning'),),
        cites_unasked=True,
    ),
    # ChatGPT plan usage runs on `OpenAIResponsesModel`, so it is probed as its own case.
    Case(
        'OpenAIResponsesModel (ChatGPT plan usage)',
        ('OpenAI ChatGPT',),
        http_probe(_openai_chatgpt),
        _needs(openai_available, 'openai') + (pytest.mark.filterwarnings('ignore:Sampling parameters.*:UserWarning'),),
        cites_unasked=True,
    ),
    Case('CerebrasModel', ('Cerebras',), http_probe(_cerebras), _needs(openai_available, 'openai'), cites_unasked=True),
    Case('CrusoeModel', ('Crusoe',), http_probe(_crusoe), _needs(openai_available, 'openai'), cites_unasked=True),
    Case(
        'DeepSeekChatModel',
        ('DeepSeek', 'DeepSeek Chat Completions'),
        http_probe(_deepseek_chat),
        _needs(openai_available, 'openai'),
        cites_unasked=True,
    ),
    Case(
        'DeepSeekResponsesModel',
        ('DeepSeek',),
        http_probe(_deepseek_responses),
        _needs(openai_available, 'openai'),
        cites_unasked=True,
    ),
    Case(
        'GitHubCopilotModel',
        ('GitHub Copilot',),
        http_probe(_github_copilot),
        _needs(openai_available, 'openai'),
        cites_unasked=True,
    ),
    Case('OllamaModel', ('Ollama',), http_probe(_ollama), _needs(openai_available, 'openai'), cites_unasked=True),
    Case(
        'OpenRouterModel',
        ('OpenRouter',),
        http_probe(_openrouter),
        _needs(openai_available, 'openai'),
        cites_unasked=True,
    ),
    Case(
        'SnowflakeModel', ('Snowflake',), http_probe(_snowflake), _needs(openai_available, 'openai'), cites_unasked=True
    ),
    Case('ZaiModel', ('Z.AI',), http_probe(_zai), _needs(openai_available, 'openai'), cites_unasked=True),
    Case(
        'BedrockMantleChatModel',
        ('Bedrock Mantle', 'Bedrock Mantle Chat Completions'),
        http_probe(_bedrock_mantle_chat),
        _needs(openai_available, 'openai'),
        cites_unasked=True,
    ),
    Case(
        'BedrockMantleResponsesModel',
        ('Bedrock Mantle',),
        http_probe(_bedrock_mantle_responses),
        _needs(openai_available, 'openai'),
        cites_unasked=True,
    ),
    Case('AnthropicModel', ('Anthropic',), http_probe(_anthropic), _needs(anthropic_available, 'anthropic')),
    Case('GroqModel', ('Groq',), legacy_http_probe(_groq), _needs(groq_available, 'groq'), takes_documents=False),
    Case('MistralModel', ('Mistral',), http_probe(_mistral), _needs(mistral_available, 'mistral')),
    Case(
        'CohereModel',
        ('Cohere',),
        legacy_http_probe(_cohere),
        _needs(cohere_available, 'cohere'),
        takes_documents=False,
    ),
    Case(
        'GoogleInteractionsModel',
        ('Google', 'Google Interactions'),
        http_probe(_google_interactions),
        _needs(google_available, 'google'),
        cites_unasked=True,
    ),
    Case(
        'GoogleModel',
        ('Google', 'Google GenerateContent'),
        http_probe(_google),
        _needs(google_available, 'google'),
        cites_unasked=True,
    ),
    Case('BedrockConverseModel', ('Bedrock',), bedrock_probe, _needs(bedrock_available, 'bedrock')),
    Case(
        'HuggingFaceModel',
        ('HuggingFace',),
        huggingface_probe,
        _needs(huggingface_available, 'huggingface'),
        takes_documents=False,
    ),
    Case('XaiModel', ('xAI',), xai_probe, _needs(xai_available, 'xai')),
    Case(
        'MCPSamplingModel', ('MCP Sampling',), mcp_sampling_probe, _needs(mcp_available, 'mcp'), takes_documents=False
    ),
    Case(
        'TypeSafeModel',
        ('TypeSafe',),
        decision_probe(_typesafe),
        _needs(typesafe_available, 'typesafe-sdk'),
        DECISION_HOLDS_WITHOUT_SENDING,
        takes_documents=False,
    ),
    Case(
        'SystemOneModel',
        ('System One',),
        decision_probe(_system_one),
        (),
        DECISION_HOLDS_WITHOUT_SENDING,
        takes_documents=False,
    ),
    Case(
        'CloudflareDecisionsModel',
        ('Cloudflare Decisions',),
        decision_probe(_cloudflare),
        (),
        DECISION_HOLDS_WITHOUT_SENDING,
        takes_documents=False,
    ),
    Case(
        'CloudflareChatModel',
        ('Cloudflare',),
        http_probe(_cloudflare_chat),
        _needs(openai_available, 'openai'),
        cites_unasked=True,
    ),
    Case(
        'OpenAIDecisionsModel',
        ('OpenAI Decisions',),
        decision_probe(_openai_decisions),
        _needs(openai_available, 'openai'),
        DECISION_HOLDS_WITHOUT_SENDING,
        takes_documents=False,
    ),
    Case(
        'OpenRouterDecisionsModel',
        ('OpenRouter Decisions',),
        decision_probe(_openrouter_decisions),
        _needs(openai_available, 'openai'),
        DECISION_HOLDS_WITHOUT_SENDING,
        takes_documents=False,
    ),
    Case(
        'GoogleDecisionsModel',
        ('Google Decisions',),
        decision_probe(_google_decisions),
        _needs(google_available, 'google'),
        DECISION_HOLDS_WITHOUT_SENDING,
        takes_documents=False,
    ),
]

SNOWFLAKE_WITHOUT_TOOLS = Case(
    'SnowflakeModel (no tools)',
    ('Snowflake',),
    http_probe(_snowflake_without_tools),
    _needs(openai_available, 'openai'),
    cites_unasked=True,
)
"""A second `SnowflakeModel` for `test_request_feature_support.py`, whose profile turns `supports_tools` and the JSON
schema output flag off: it adds the flag-off side for a model that goes over HTTP, which `MCPSamplingModel`, the only
other case with `supports_tools` off, doesn't. It isn't in `CASES`, so the settings checks keep one case per class."""


SUPPORTED_BY_LISTS = parse_supported_by_lists()
"""Every field's documented list, parsed once from `settings.py`."""

DOCUMENTED_NAMES = {name for names in SUPPORTED_BY_LISTS.values() for name in names}
PROBED_NAMES = {name for case in CASES for name in case.names}


async def _forwarded_fields(
    case: Case,
    baseline: str,
    probe_values: dict[str, tuple[object, ...]] = PROBE_VALUES,
    shape: RequestShape = PLAIN_REQUEST,
) -> tuple[set[str], set[str]]:
    """The fields whose presence changes what `case` puts on the wire, and those it warned about ignoring."""
    forwarded: set[str] = set()
    warned: set[str] = set()
    for field_name, values in probe_values.items():
        for value in values:
            settings: ModelSettings = {field_name: value}  # pyright: ignore[reportAssignmentType]
            result = await case.probe(settings, shape)
            # A probe that recorded nothing means the request died before the recorder ran; scoring
            # that as "not forwarded" would let a harness failure quietly agree with a stale list.
            assert result.payload is not None, f'{case.id} sent no request while probing {field_name}'
            warned |= result.observed.warned
            if result.payload != baseline:
                forwarded.add(field_name)
                break
    return forwarded, warned


@pytest.mark.parametrize('case', [pytest.param(case, id=case.id, marks=case.marks) for case in CASES])
async def test_supported_by_lists_match_the_wire(case: Case, allow_model_requests: None):
    """Every `Supported by:` list names exactly the models that send the field."""
    baseline_result = await case.probe({})
    baseline = baseline_result.payload
    assert baseline is not None, f'{case.id} sent nothing for the probe to record'
    # Without this, a request that varies between identical calls makes every field differ from the
    # baseline, and the whole matrix reads as "forwarded" instead of failing.
    assert (await case.probe({})).payload == baseline, (
        f'{case.id} builds a different request for identical settings, so the probe cannot separate a '
        f'forwarded field from noise'
    )

    forwarded, warned = await _forwarded_fields(case, baseline)

    document_shape = DOCUMENT_REQUEST if case.takes_documents else PLAIN_REQUEST
    document_baseline = (await case.probe({}, document_shape)).payload
    assert document_baseline is not None, f'{case.id} sent nothing for a request with a document'
    document_forwarded, document_warned = await _forwarded_fields(
        case, document_baseline, DOCUMENT_PROBE_VALUES, document_shape
    )
    forwarded |= document_forwarded
    warned |= document_warned

    documented = {
        name for name in [*PROBE_VALUES, *DOCUMENT_PROBE_VALUES] if set(SUPPORTED_BY_LISTS[name]) & set(case.names)
    }

    assert forwarded == documented, (
        f'{case.id} disagrees with its `Supported by:` lists in `pydantic_ai/settings.py`.\n'
        f'  sends, but {case.names} is missing from: {sorted(forwarded - documented)}\n'
        f'  does not send, but {case.names} is listed on: {sorted(documented - forwarded)}'
    )

    # The model's own declaration of what it ignores, which drives `UnsupportedSettingWarning`, has to agree with
    # the lists, and so with the wire. `max_retries` is pinned to the wire by `RETRY_CASES` instead.
    undocumented = {
        name
        for name in [*PROBE_VALUES, *DOCUMENT_PROBE_VALUES, *ATTEMPT_COUNTED]
        if name not in FRAMEWORK_ENFORCED and not set(SUPPORTED_BY_LISTS[name]) & set(case.names)
    }
    unsupported = baseline_result.observed.unsupported
    undeclared = case.holds_without_sending | ({'citations'} if case.cites_unasked else set[str]())
    assert unsupported == undocumented - undeclared, (
        f'{case.id} declares it ignores {sorted(unsupported)}, but its `Supported by:` lists leave out '
        f'{sorted(undocumented - undeclared)}'
    )

    warned |= (await case.probe({'max_retries': 0})).observed.warned
    assert warned == unsupported & WARNED_SETTINGS


@pytest.mark.parametrize(
    'case',
    [
        pytest.param(case, id=case.id, marks=case.marks)
        for case in CASES
        if case.id in {'CerebrasModel', 'OpenRouterModel', 'SnowflakeModel', 'ZaiModel'}
    ],
)
async def test_extra_body_none_sends_the_same_request(case: Case, allow_model_requests: None):
    """`extra_body=None` means no extra body on the models whose converters merge their own fields into it."""
    baseline = (await case.probe({})).payload
    assert baseline is not None
    assert (await case.probe({'extra_body': None})).payload == baseline


def test_hand_maintained_fields_are_the_only_unprobed_ones():
    """Every field is either probed above or explicitly hand-maintained — none silently unchecked."""
    assert set(SUPPORTED_BY_LISTS) == set(PROBE_VALUES) | set(DOCUMENT_PROBE_VALUES) | HAND_MAINTAINED | ATTEMPT_COUNTED


def test_every_documented_name_is_probed():
    """No list may name a model the probe does not cover, so a rename cannot go unnoticed."""
    assert DOCUMENTED_NAMES <= PROBED_NAMES, (
        f'named in `Supported by:` lists but never probed: {sorted(DOCUMENTED_NAMES - PROBED_NAMES)}'
    )


_NOT_API_BACKED = frozenset(
    {
        'WrapperModel',
        'InstrumentedModel',
        'ConcurrencyLimitedModel',
        'FallbackModel',
        'FunctionModel',
        'TestModel',
        'BatchedModel',
    }
)
"""Model classes that wrap or stand in for another model, so they have no wire of their own to probe."""


def test_every_api_backed_model_class_is_probed():
    """A new `Model` class in a `pydantic_ai.models` module has to join `CASES`.

    The walk is not recursive: a provider package such as `models.openai` counts the classes its `__init__`
    re-exports from its submodules, and a model it does not re-export would escape it.

    Derived from the package rather than a hardcoded list because the hardcoded list is the failure
    this file exists to prevent: `CrusoeModel`, `SnowflakeModel` and the Bedrock Mantle models drifted
    out of the `Supported by:` lists exactly by being added and never enumerated anywhere.
    """
    discovered: set[str] = set()
    for module_info in pkgutil.iter_modules(models.__path__, f'{models.__name__}.'):
        try:
            module = importlib.import_module(module_info.name)
        except ImportError:  # pragma: lax no cover
            continue  # an optional provider SDK isn't installed; its classes can't be probed either
        for name, obj in vars(module).items():
            if not isinstance(obj, type) or isinstance(obj, types.GenericAlias):
                continue
            if obj.__module__ != module_info.name and not obj.__module__.startswith(f'{module_info.name}.'):
                continue
            if not issubclass(obj, Model):
                continue
            # An abstract base such as `DecisionModel` has no wire of its own; its concrete subclasses are probed.
            if not inspect.isabstract(cast('type[Model[Any]]', obj)):
                discovered.add(name)

    unprobed = discovered - _NOT_API_BACKED - {case.id for case in CASES}
    assert not unprobed, f'model classes with no probe case, so no `Supported by:` list covers them: {sorted(unprobed)}'


def test_no_caveat_describes_a_different_setting():
    """A caveat naming a `ModelSettings` field must name the field it sits on.

    `_parse_bullets` drops everything after the first `(` so the equality assertion stays about model
    names, which leaves caveat text unchecked — and a bulk edit did once copy `tool_choice`'s caveats
    onto `top_p`, where they read as confident nonsense. This closes that gap.
    """
    fields = set(SUPPORTED_BY_LISTS)
    misplaced = {
        f'{field_name}: {caveat}'
        for field_name, caveats in parse_caveats().items()
        for caveat in caveats
        for referenced in re.findall(r'`([a-z_]+)`', caveat)
        if referenced in fields and referenced != field_name
    }
    assert not misplaced, f'caveats describing another setting: {sorted(misplaced)}'


# `max_retries` leaves every request it governs byte-identical, so the payload diff above can't see it.
# Instead, each model below is answered with a retryable error, and the probe counts how many times the
# SDK sends the request: with no setting, with `max_retries=0`, and with `max_retries=1`.

RETRYABLE_STATUS = 503
RETRY_NOW_HEADERS = {'retry-after-ms': '1', 'retry-after': '0.001'}
"""Ask for a 1ms wait, so the SDKs that honor these headers retry without a real backoff."""


async def _count_attempts(
    build: Callable[[Any], Model],
    settings: ModelSettings,
    *,
    legacy_http: bool = False,
    decision: bool = False,
    status: int = RETRYABLE_STATUS,
) -> int:
    """How many times the model's SDK sends one request that keeps failing with `status`."""
    attempts = 0

    def handle(request: Any) -> Any:
        nonlocal attempts
        attempts += 1
        response_class = httpx.Response if legacy_http else httpx2.Response
        return response_class(status, json={'error': {'message': 'probe', 'type': 'probe'}}, headers=RETRY_NOW_HEADERS)

    client: Any = (
        httpx.AsyncClient(transport=httpx.MockTransport(handle))
        if legacy_http
        else httpx2.AsyncClient(transport=httpx2.MockTransport(handle))
    )
    try:
        model = build(client)
        await (run_decision_probe_request if decision else run_probe_request)(model, settings)
    finally:
        await client.aclose()
    return attempts


def _google_with_client_retries(client: httpx2.AsyncClient) -> Model:
    """Google makes no retries by default; give the provider some, retrying a status Google wouldn't by itself."""
    retry_options = HttpRetryOptions(attempts=4, initial_delay=0.001, max_delay=0.001, http_status_codes=[418])
    return GoogleModel(
        'gemini-2.5-flash',
        provider=GoogleProvider(api_key=PROBE_KEY, http_client=client, retry_options=retry_options),
    )


def _mistral_with_client_retries(client: httpx2.AsyncClient) -> Model:
    """Mistral makes no retries by default; give the client a `retry_config` bounded by elapsed time."""
    retry_config = MistralRetryConfig('backoff', BackoffStrategy(1, 1, 1.0, 50), retry_connection_errors=True)
    mistral = Mistral(api_key=PROBE_KEY, async_client=client, retry_config=retry_config)
    return MistralModel('mistral-large-latest', provider=MistralProvider(mistral_client=mistral))


def _anthropic_bedrock(client: httpx2.AsyncClient) -> Model:
    bedrock = AsyncAnthropicBedrock(
        aws_access_key=PROBE_KEY, aws_secret_key=PROBE_KEY, aws_region='us-east-1', http_client=client
    )
    return AnthropicModel(
        'us.anthropic.claude-sonnet-4-5-20250929-v1:0', provider=AnthropicProvider(anthropic_client=bedrock)
    )


def _anthropic_vertex(client: httpx2.AsyncClient) -> Model:
    vertex = AsyncAnthropicVertex(project_id='probe', region='us-east5', access_token=PROBE_KEY, http_client=client)
    return AnthropicModel('claude-sonnet-4-5', provider=AnthropicProvider(anthropic_client=vertex))


def _claude_agent_with_client(client: httpx2.AsyncClient) -> Model:
    """`ClaudeAgentModel` retries through its Anthropic client, as Claude Code itself is set not to: count that client's
    attempts. `test_a_failed_request_is_retried` in `test_claude_agent.py` covers the retry reaching a new session."""
    provider = ClaudeAgentProvider()
    provider._client = provider.client.with_options(http_client=client)  # pyright: ignore[reportPrivateUsage]
    return ClaudeAgentModel('claude-sonnet-4-5', provider=provider)


def _no_backoff(response: object, retries: int) -> float:
    return 0


_mistral_retry_clock = types.SimpleNamespace(time=partial(next, itertools.count(step=0.02)))
"""Stands in for `time` in Mistral's retry loop: each reading is 20 ms later, so the client's 50 ms budget runs out after
the same attempts however long an attempt really takes."""


@dataclass(frozen=True)
class RetryCase:
    """One model, the `Supported by:` names that cover it, and the attempts it makes with each `max_retries`."""

    id: str
    names: tuple[str, ...]
    build: Callable[[Any], Model]
    attempts: tuple[int, int, int]
    """Attempts with no setting, with `max_retries=0`, and with `max_retries=1`."""
    legacy_http: bool = False
    decision: bool = False
    status: int = RETRYABLE_STATUS
    sdk_patches: tuple[tuple[str, object], ...] = ()
    """SDK internals to patch where the SDK would otherwise wait a second or more between attempts, or read a real clock."""
    marks: tuple[pytest.MarkDecorator, ...] = ()

    @property
    def forwards_max_retries(self) -> bool:
        default, *overridden = self.attempts
        return any(attempts != default for attempts in overridden)


_OPENAI = _needs(openai_available, 'openai')
RETRY_CASES = [
    RetryCase('OpenAIChatModel', ('OpenAI',), _openai_chat, (3, 1, 2), marks=_OPENAI),
    RetryCase('OpenAIResponsesModel', ('OpenAI',), _openai_responses, (3, 1, 2), marks=_OPENAI),
    RetryCase('OpenAICodexModel', ('OpenAI Codex',), _openai_codex, (3, 1, 2), marks=_OPENAI),
    RetryCase(
        'OpenAIResponsesModel (ChatGPT plan usage)', ('OpenAI ChatGPT',), _openai_chatgpt, (3, 1, 2), marks=_OPENAI
    ),
    RetryCase('CerebrasModel', ('Cerebras',), _cerebras, (3, 1, 2), marks=_OPENAI),
    RetryCase('CrusoeModel', ('Crusoe',), _crusoe, (3, 1, 2), marks=_OPENAI),
    RetryCase('DeepSeekChatModel', ('DeepSeek',), _deepseek_chat, (3, 1, 2), marks=_OPENAI),
    RetryCase('DeepSeekResponsesModel', ('DeepSeek',), _deepseek_responses, (3, 1, 2), marks=_OPENAI),
    RetryCase('GitHubCopilotModel', ('GitHub Copilot',), _github_copilot, (3, 1, 2), marks=_OPENAI),
    RetryCase('OllamaModel', ('Ollama',), _ollama, (3, 1, 2), marks=_OPENAI),
    RetryCase('OpenRouterModel', ('OpenRouter',), _openrouter, (3, 1, 2), marks=_OPENAI),
    RetryCase('SnowflakeModel', ('Snowflake',), _snowflake, (3, 1, 2), marks=_OPENAI),
    RetryCase('ZaiModel', ('Z.AI',), _zai, (3, 1, 2), marks=_OPENAI),
    RetryCase('BedrockMantleChatModel', ('Bedrock Mantle',), _bedrock_mantle_chat, (3, 1, 2), marks=_OPENAI),
    RetryCase('BedrockMantleResponsesModel', ('Bedrock Mantle',), _bedrock_mantle_responses, (3, 1, 2), marks=_OPENAI),
    RetryCase(
        'OpenAIDecisionsModel', ('OpenAI Decisions',), _openai_decisions, (3, 1, 2), decision=True, marks=_OPENAI
    ),
    RetryCase(
        'OpenRouterDecisionsModel',
        ('OpenRouter Decisions',),
        _openrouter_decisions,
        (3, 1, 2),
        decision=True,
        marks=_OPENAI,
    ),
    RetryCase('AnthropicModel', ('Anthropic',), _anthropic, (3, 1, 2), marks=_needs(anthropic_available, 'anthropic')),
    RetryCase(
        'ClaudeAgentModel',
        ('Claude Agent',),
        _claude_agent_with_client,
        (3, 1, 2),
        marks=_needs(claude_agent_available, 'claude-agent-sdk'),
    ),
    # Below anthropic 2.6, a copy of `AsyncAnthropicBedrock` builds its own HTTP client unless handed this one, which
    # would send the retries past the mock transport; `AsyncAnthropicVertex` has to keep its region and project.
    RetryCase(
        'AnthropicModel[bedrock]',
        ('Anthropic',),
        _anthropic_bedrock,
        (3, 1, 2),
        # `AsyncAnthropicBedrock` signs requests with botocore, which comes with the `bedrock` extra.
        marks=_needs(anthropic_available, 'anthropic') + _needs(bedrock_available, 'bedrock'),
    ),
    RetryCase(
        'AnthropicModel[vertex]',
        ('Anthropic',),
        _anthropic_vertex,
        (3, 1, 2),
        marks=_needs(anthropic_available, 'anthropic'),
    ),
    RetryCase('GroqModel', ('Groq',), _groq, (3, 1, 2), legacy_http=True, marks=_needs(groq_available, 'groq')),
    # Cohere ignores a sub-second `Retry-After` and backs off for a second or more instead.
    RetryCase(
        'CohereModel',
        ('Cohere',),
        _cohere,
        (3, 1, 2),
        legacy_http=True,
        sdk_patches=(('cohere.core.http_client._retry_timeout', _no_backoff),),
        marks=_needs(cohere_available, 'cohere'),
    ),
    # Without the provider's `retry_options`, the SDK's default delays apply, starting at a second.
    RetryCase(
        'GoogleModel',
        ('Google GenerateContent',),
        _google,
        (1, 1, 2),
        sdk_patches=(('google.genai._api_client._RETRY_MAX_DELAY', 0.001),),
        marks=_needs(google_available, 'google'),
    ),
    # The per-request retry options keep the provider's delays and its status codes: 418 is retried at all only
    # because the provider's `retry_options` say so.
    RetryCase(
        'GoogleModel[retry_options]',
        ('Google GenerateContent',),
        _google_with_client_retries,
        (4, 1, 2),
        status=418,
        marks=_needs(google_available, 'google'),
    ),
    # Like `GoogleModel`: no retries without the provider's `retry_options`, and the SDK's default delays apply.
    RetryCase(
        'GoogleDecisionsModel',
        ('Google Decisions',),
        _google_decisions,
        (1, 1, 2),
        decision=True,
        sdk_patches=(('google.genai._api_client._RETRY_MAX_DELAY', 0.001),),
        marks=_needs(google_available, 'google'),
    ),
    RetryCase('MistralModel', ('Mistral',), _mistral, (1, 1, 1), marks=_needs(mistral_available, 'mistral')),
    # Mistral bounds retries by elapsed time, so the count can only be set to `0`; `1` keeps the client's config.
    RetryCase(
        'MistralModel[retry_config]',
        ('Mistral',),
        _mistral_with_client_retries,
        (3, 1, 3),
        sdk_patches=(('mistralai.client.utils.retries.time', _mistral_retry_clock),),
        marks=_needs(mistral_available, 'mistral'),
    ),
    RetryCase(
        'TypeSafeModel',
        ('TypeSafe',),
        _typesafe,
        (3, 1, 2),
        decision=True,
        marks=_needs(typesafe_available, 'typesafe-sdk'),
    ),
    RetryCase('SystemOneModel', ('System One',), _system_one, (1, 1, 1), decision=True),
    RetryCase('CloudflareDecisionsModel', ('Cloudflare Decisions',), _cloudflare, (1, 1, 1), decision=True),
    RetryCase('CloudflareChatModel', ('Cloudflare',), _cloudflare_chat, (3, 1, 2), marks=_OPENAI),
]
"""Every model reached over a mockable HTTP client.

Bedrock and xAI retry inside botocore and a gRPC channel, which no per-request option reaches.
"""


@pytest.mark.parametrize('case', [pytest.param(case, id=case.id, marks=case.marks) for case in RETRY_CASES])
async def test_max_retries_sets_how_many_attempts_the_sdk_makes(
    case: RetryCase, allow_model_requests: None, monkeypatch: pytest.MonkeyPatch
):
    for target, value in case.sdk_patches:
        monkeypatch.setattr(target, value)

    attempts: list[int] = []
    variants: tuple[ModelSettings, ...] = ({}, {'max_retries': 0}, {'max_retries': 1})
    for settings in variants:
        count = await _count_attempts(
            case.build,
            settings,
            legacy_http=case.legacy_http,
            decision=case.decision,
            status=case.status,
        )
        attempts.append(count)

    assert tuple(attempts) == case.attempts


def test_max_retries_supported_by_list_matches_the_attempts():
    """`max_retries` is listed for exactly the models whose attempt count it changes."""
    forwarded = {name for case in RETRY_CASES if case.forwards_max_retries for name in case.names}
    assert set(SUPPORTED_BY_LISTS['max_retries']) == forwarded


@pytest.mark.skipif(not anthropic_available() or not bedrock_available(), reason='anthropic or bedrock not installed')
async def test_max_retries_keeps_the_bedrock_client_aws_profile(
    allow_model_requests: None, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
):
    """The retrying copy signs with the client's `aws_profile`, which `with_options()` drops below anthropic 2.6."""
    credentials = tmp_path / 'credentials'
    credentials.write_text('[probe-profile]\naws_access_key_id = AKIAPROBEPROFILE\naws_secret_access_key = probe\n')
    monkeypatch.setenv('AWS_SHARED_CREDENTIALS_FILE', str(credentials))
    monkeypatch.setenv('AWS_CONFIG_FILE', str(tmp_path / 'config'))
    monkeypatch.setenv('AWS_EC2_METADATA_DISABLED', 'true')
    for name in (
        'AWS_ACCESS_KEY_ID',
        'AWS_SECRET_ACCESS_KEY',
        'AWS_SESSION_TOKEN',
        'AWS_PROFILE',
        'AWS_BEARER_TOKEN_BEDROCK',
    ):
        monkeypatch.delenv(name, raising=False)

    authorizations: list[str] = []

    def handle(request: httpx2.Request) -> httpx2.Response:
        authorizations.append(request.headers['authorization'])
        return httpx2.Response(RETRYABLE_STATUS, json={'message': 'probe'}, headers=RETRY_NOW_HEADERS)

    async with httpx2.AsyncClient(transport=httpx2.MockTransport(handle)) as client:
        bedrock = AsyncAnthropicBedrock(aws_profile='probe-profile', aws_region='us-east-1', http_client=client)
        model = AnthropicModel(
            'us.anthropic.claude-sonnet-4-5-20250929-v1:0', provider=AnthropicProvider(anthropic_client=bedrock)
        )
        await run_probe_request(model, {'max_retries': 1})

    assert len(authorizations) == 2
    assert all('Credential=AKIAPROBEPROFILE/' in authorization for authorization in authorizations)


def test_google_sampling_params_ignored_on_documented_models():
    from pydantic_ai.profiles.google import google_model_profile

    for model_name in (
        'gemini-3.5-flash',
        'gemini-3.5-flash-lite',
        'gemini-3.6-flash',
        'gemini-3.7-flash',
        'gemini-3.8-flash',
        'gemini-4-argon',
    ):
        profile = google_model_profile(model_name)
        assert profile is not None
        assert profile.get('google_ignores_sampling_params') is True


def test_google_sampling_params_sent_on_uncovered_models():
    from pydantic_ai.profiles.google import google_model_profile

    for model_name in (
        'gemini-2.0-flash',
        'gemini-2.5-flash',
        'gemini-3.0-flash',
        'gemini-3.1-flash',
        'brand-new-model-name',
    ):
        profile = google_model_profile(model_name)
        assert profile is not None
        assert profile.get('google_ignores_sampling_params', False) is False


def test_google_interactions_declares_sampling_params_on_documented_models():
    from pydantic_ai.profiles.google import google_interactions_model_profile

    profile = google_interactions_model_profile('gemini-3.8-flash')
    assert profile.get('google_ignores_sampling_params') is True
    assert google_interactions_model_profile('gemini-2.5-flash').get('google_ignores_sampling_params', False) is False
