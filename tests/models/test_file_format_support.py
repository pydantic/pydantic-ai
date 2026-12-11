"""Which media types each provider reads, probed with one small file per type (#12052).

`test_probe` sends every file in `tests/assets/formats/` to each configuration in `PROBE_MODELS`,
once in the user prompt and once as a tool result, and records what happened to it in `file_format_support.json`:

- `read`: the answer names what the file shows, so the model read it;
- `ignored`: the request succeeded, but the answer doesn't name it;
- `rejected_by_provider`: the provider answered with an error;
- `rejected_by_adapter`: the model class refused it before sending, or can't send that type in a tool result.

The probe turns off the profile's own file-input flags, so a file reaches the adapter and the provider even where the
profile says the model can't read it; that's how the recordings can show the profile is wrong. Re-recording
(`--record-mode=rewrite`) rewrites the probed entries of `file_format_support.json` and the table in `docs/input.md`
from what providers answer now. To reclassify the existing recordings without sending anything, run with
`UPDATE_FILE_FORMAT_SUPPORT=1` and `--record-mode=none`, which fails on a missing recording instead of making one.

`test_profile_agrees_with_probe` needs no recordings: for every probed case, `unsupported_file_input` with the
model's real profile says the file can't be read exactly where the probe saw it rejected, and says it can where the
probe saw it read. An `ignored` file isn't checked: the provider took it, so it isn't a request-breaking error.
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import pytest
from _pytest.fixtures import SubRequest

from pydantic_ai import BinaryContent
from pydantic_ai._file_input import SendableFile, unsupported_file_input
from pydantic_ai.direct import model_request
from pydantic_ai.exceptions import ModelAPIError, ModelFeatureUnsupportedError, ModelHTTPError, UserError
from pydantic_ai.messages import ModelMessage, ModelRequest, ModelResponse, ToolCallPart, ToolReturnPart, UserPromptPart
from pydantic_ai.models import Model, ModelRequestParameters
from pydantic_ai.profiles import ModelProfile
from pydantic_ai.settings import ModelSettings
from pydantic_ai.tools import ToolDefinition

from ..conftest import try_import
from .test_multimodal_tool_returns import (
    MODEL_CONFIGS,
    ProviderName,
    api_keys,  # pyright: ignore[reportUnusedImport]  # noqa: F401 (fixture)
    create_model,
    is_provider_available,
)

with try_import():
    from google.genai import __version__ as google_genai_version
    from google.genai.types import HttpRetryOptions

    from pydantic_ai.providers.bedrock import BedrockProvider
    from pydantic_ai.providers.google_cloud import GoogleCloudProvider
    from pydantic_ai.providers.xai import XaiProvider

# A recording run rewrites `file_format_support.json` from each probe case and renders the docs table from it, so the
# whole module runs on one xdist worker.
pytestmark = [pytest.mark.vcr, pytest.mark.xdist_group('file_format_support')]

FORMATS_DIR = Path(__file__).parents[1] / 'assets/formats'

PROBE_MODELS: dict[ProviderName, str] = {
    **{provider: model_name for provider, (model_name, _) in MODEL_CONFIGS.items()},
    # A new recording has to use a current model; `gpt-5-mini` retires on 2026-12-11.
    'openai_chat': 'gpt-6.1-terra',
    'openai_responses': 'gpt-6.1-terra',
    # Groq no longer serves the matrix's `meta-llama/llama-4-maverick-17b-128e-instruct`.
    'groq': 'qwen/qwen3.8-27b',
}
"""The model probed per configuration of the multimodal matrix. Gemini 2.5 is left out: it's deprecated, so it can't be
recorded again, and Gemini 3 replaces it."""
del PROBE_MODELS['google_2_5']
PROBED = [pytest.param(provider, id=provider) for provider in PROBE_MODELS]

PROBE_SETTINGS: dict[ProviderName, ModelSettings] = {
    # Over Chat Completions, OpenAI rejects tools while `gpt-6.1-terra` reasons, and the tool-result probe offers one.
    'openai_chat': ModelSettings(thinking=False),
}


Kind = Literal['image', 'audio', 'video', 'document']


@dataclass(frozen=True)
class Format:
    file: str
    media_type: str
    kind: Kind
    shows: tuple[str, ...]
    """Words the answer uses when the model read the file; any one of them counts."""


IMAGE = ('kiwi',)
AUDIO = ('marcelo',)
# A camera on a tripod, its monitor showing the scene, in a desert canyon. Models name any of these.
VIDEO = ('camera', 'tripod', 'monitor', 'canyon', 'desert')
TEXT = ('pineapple',)
# `dummy.pdf` and `dummy.pptx` read "Dummy PDF file" and "Dummy PPTX file", "A single slide used to test document input".
DUMMY = ('dummy', 'document input')

FORMATS: tuple[Format, ...] = (
    Format('image.png', 'image/png', 'image', IMAGE),
    Format('image.jpg', 'image/jpeg', 'image', IMAGE),
    Format('image.gif', 'image/gif', 'image', IMAGE),
    Format('image.webp', 'image/webp', 'image', IMAGE),
    Format('image.heic', 'image/heic', 'image', IMAGE),
    Format('image.avif', 'image/avif', 'image', IMAGE),
    Format('image.bmp', 'image/bmp', 'image', IMAGE),
    Format('image.tiff', 'image/tiff', 'image', IMAGE),
    Format('audio.wav', 'audio/wav', 'audio', AUDIO),
    Format('audio.mp3', 'audio/mpeg', 'audio', AUDIO),
    Format('audio.flac', 'audio/flac', 'audio', AUDIO),
    Format('audio.ogg', 'audio/ogg', 'audio', AUDIO),
    Format('audio.opus', 'audio/opus', 'audio', AUDIO),
    Format('audio.aac', 'audio/aac', 'audio', AUDIO),
    Format('audio.m4a', 'audio/mp4', 'audio', AUDIO),
    Format('audio.aiff', 'audio/aiff', 'audio', AUDIO),
    Format('video.mp4', 'video/mp4', 'video', VIDEO),
    Format('video.mov', 'video/quicktime', 'video', VIDEO),
    Format('video.webm', 'video/webm', 'video', VIDEO),
    Format('video.mkv', 'video/x-matroska', 'video', VIDEO),
    Format('video.flv', 'video/x-flv', 'video', VIDEO),
    Format('video.mpeg', 'video/mpeg', 'video', VIDEO),
    Format('video.wmv', 'video/x-ms-wmv', 'video', VIDEO),
    Format('video.3gp', 'video/3gpp', 'video', VIDEO),
    Format('document.pdf', 'application/pdf', 'document', DUMMY),
    Format('document.txt', 'text/plain', 'document', TEXT),
    Format('document.md', 'text/markdown', 'document', TEXT),
    Format('document.csv', 'text/csv', 'document', TEXT),
    Format('document.html', 'text/html', 'document', TEXT),
    Format(
        'document.docx',
        'application/vnd.openxmlformats-officedocument.wordprocessingml.document',
        'document',
        TEXT,
    ),
    Format('document.xlsx', 'application/vnd.openxmlformats-officedocument.spreadsheetml.sheet', 'document', TEXT),
    Format(
        'document.pptx',
        'application/vnd.openxmlformats-officedocument.presentationml.presentation',
        'document',
        DUMMY,
    ),
)

FilePath = Literal['user_prompt', 'tool_return']
Outcome = Literal['read', 'ignored', 'rejected_by_provider', 'rejected_by_adapter']

PROMPT = 'Describe the attached file in one short sentence, naming the main thing it shows, says or contains.'
TOOL_PROMPT = 'Call `get_file`, then describe the file it returns in one short sentence, naming the main thing in it.'
GET_FILE = ToolDefinition(name='get_file', description='Returns the file.', parameters_json_schema={'type': 'object'})

_MEDIA_TYPE_SETS = (
    'supported_image_media_types',
    'supported_audio_media_types',
    'supported_video_media_types',
    'supported_document_media_types',
)


def probe_profile(profile: ModelProfile) -> ModelProfile:
    """The profile with its own file-input checks turned off, so only the adapter and the provider decide."""
    probed = ModelProfile(**profile)
    for key in _MEDIA_TYPE_SETS:
        probed.pop(key, None)
    probed.update(
        supports_image_input=True,
        supports_audio_file_input=True,
        supports_video_input=True,
        supports_document_input=True,
    )
    return probed


SUPPORT_FILE = Path(__file__).with_name('file_format_support.json')
"""What `test_probe` recorded, by `<provider>/<path>` and file name. A recording run rewrites its own entries."""


def load_support() -> dict[str, dict[str, Outcome]]:
    return json.loads(SUPPORT_FILE.read_text())


def _file(fmt: Format) -> BinaryContent:
    return BinaryContent((FORMATS_DIR / fmt.file).read_bytes(), media_type=fmt.media_type, identifier=fmt.file)


def _messages(path: FilePath, file: BinaryContent) -> list[ModelMessage]:
    if path == 'user_prompt':
        return [ModelRequest(parts=[UserPromptPart([PROMPT, file])])]
    return [
        ModelRequest(parts=[UserPromptPart(TOOL_PROMPT)]),
        ModelResponse(parts=[ToolCallPart('get_file', {}, tool_call_id='call_get_file')]),
        ModelRequest(parts=[ToolReturnPart('get_file', file, tool_call_id='call_get_file')]),
    ]


SERVER_FAULTS: dict[ProviderName, set[str]] = {
    # Answered with HTTP 500 `Internal error encountered.` on every attempt, recorded on 2026-11-30 and again on
    # 2026-12-02, where the other Office formats get a 400. Counted as a rejection, since the file can't be sent.
    'google_vertex_interactions': {'document.xlsx'},
}
"""Formats a provider answers with a server error every time. Any other 5xx fails the probe rather than being pinned."""


async def _probe(
    model: Model, provider: ProviderName, path: FilePath, fmt: Format, settings: ModelSettings | None
) -> Outcome:
    file = _file(fmt)
    # Core replaces a tool-returned file the adapter can't send with a note, so there's nothing to send.
    if path == 'tool_return' and unsupported_file_input(file, model.profile) is not None:
        return 'rejected_by_adapter'
    try:
        response = await model_request(
            model,
            _messages(path, file),
            model_settings=settings,
            # Offered only where history calls it: given the tool next to the file, a model may call it instead.
            model_request_parameters=ModelRequestParameters(function_tools=[GET_FILE] if path == 'tool_return' else []),
        )
    except ModelHTTPError as e:
        if e.status_code >= 500 and fmt.file not in SERVER_FAULTS.get(provider, set()):
            # A one-off server fault says nothing about the file; re-record rather than pin it as a verdict.
            raise  # pragma: no cover
        return 'rejected_by_provider'
    except ModelFeatureUnsupportedError:
        # The adapter refused a file it can't send; checked first, as it's also a `ModelAPIError`.
        return 'rejected_by_adapter'
    except ModelAPIError:
        # Any other API error, such as Pydantic AI refusing the request for a reason that isn't the file, needs a look.
        raise  # pragma: no cover
    # Adapters refuse a type they can't encode with one of these: Bedrock raises `ValueError` for an unknown media type,
    # and OpenAI Chat's audio mapping asserts the format.
    except (UserError, NotImplementedError, RuntimeError, ValueError, AssertionError):
        return 'rejected_by_adapter'
    answer = (response.text or '').lower()
    return 'read' if any(word in answer for word in fmt.shows) else 'ignored'


def _support_key(provider: ProviderName, path: FilePath) -> str:
    return f'{provider}/{path}'


def _updates_results(request: pytest.FixtureRequest) -> bool:
    """Whether to write the outcomes and the docs table: when recording, or when asked to reclassify recordings."""
    return bool(os.environ.get('UPDATE_FILE_FORMAT_SUPPORT')) or request.config.getoption('record_mode') not in (
        None,
        'none',
    )


def _vertex_provider(project: str) -> GoogleCloudProvider:
    """A Google Cloud provider that makes the four attempts per request the recordings were made with.

    The recordings come from `google-genai` 2, whose default is four attempts. Version 3 defaults to five, so on a
    recorded 500 a replay would read past it into the next file's recording. Version 2 doesn't replay them with
    `attempts=4` set, so it keeps its default.
    """
    retry_options = HttpRetryOptions(attempts=4) if int(google_genai_version.split('.')[0]) >= 3 else None
    return GoogleCloudProvider(
        project=project, location=os.getenv('GOOGLE_LOCATION', 'global'), retry_options=retry_options
    )


@pytest.fixture
def probe_vertex_provider(request: SubRequest, vertex_provider_auth: None) -> GoogleCloudProvider | None:
    """The Google Cloud provider for a `google_vertex*` probe, and `None` for the others.

    The recorded URIs name the `pydantic-ai` placeholder project, so CI replays them without a real one.
    """
    if 'google_vertex' not in request.node.name:
        return None
    if not is_provider_available('google_vertex'):  # pragma: no cover
        pytest.skip('google is not installed')
    project = os.getenv('GOOGLE_CLOUD_PROJECT', os.getenv('GOOGLE_PROJECT'))
    if not project and os.getenv('CI'):
        project = 'pydantic-ai'
    if not project:  # pragma: no cover
        pytest.skip('GOOGLE_CLOUD_PROJECT not set')
    return _vertex_provider(project)


@pytest.mark.moves_cache_prefix(reason='each request is its own one-off conversation, with a different file')
@pytest.mark.parametrize('path', ['user_prompt', 'tool_return'])
@pytest.mark.parametrize('provider', PROBED)
async def test_probe(
    provider: ProviderName,
    path: FilePath,
    api_keys: dict[str, str],  # noqa: F811
    bedrock_provider: BedrockProvider,
    xai_provider: XaiProvider | None,
    probe_vertex_provider: GoogleCloudProvider | None,
    allow_model_requests: None,
    request: pytest.FixtureRequest,
):
    if not is_provider_available(provider):  # pragma: no cover
        pytest.skip(f'{provider} is not installed')
    model = create_model(
        provider,
        api_keys,
        bedrock_provider,
        xai_provider,
        probe_vertex_provider,
        profile=probe_profile,
        model_name=PROBE_MODELS[provider],
    )
    outcomes: dict[str, Outcome] = {
        fmt.file: await _probe(model, provider, path, fmt, PROBE_SETTINGS.get(provider)) for fmt in FORMATS
    }
    key = _support_key(provider, path)
    if _updates_results(request):  # pragma: no cover
        support = load_support()
        support[key] = outcomes
        SUPPORT_FILE.write_text(json.dumps(dict(sorted(support.items())), indent=2) + '\n')
    assert outcomes == load_support()[key]


_PPTX_NOT_JUDGED = {'document.pptx'}
"""`DocumentMediaType` doesn't list PPTX, so the profile can't judge it, though these adapters refuse it."""

KNOWN_DISAGREEMENTS: dict[ProviderName, set[str]] = {
    # The Gemini API reads TIFF now; it rejected it when the profile was written (2026-11-04).
    'google_gemini3': {'image.tiff'},
    'google_interactions': {'image.tiff'},
    # Vertex AI rejects Office documents for `gemini-3-flash-preview`; over Interactions, text documents too.
    'google_vertex': {'document.docx', 'document.xlsx', 'document.pptx'},
    'google_vertex_interactions': {
        'image.tiff',
        'document.txt',
        'document.md',
        'document.html',
        'document.docx',
        'document.xlsx',
        'document.pptx',
    },
    'openai_chat': _PPTX_NOT_JUDGED,
    'anthropic': _PPTX_NOT_JUDGED,
    'bedrock_claude': _PPTX_NOT_JUDGED,
    'bedrock_nova': _PPTX_NOT_JUDGED,
    'mistral': _PPTX_NOT_JUDGED,
}
"""Files the probe and the model's profile disagree on today, each to be fixed in the profile and removed from here.

The test fails both on a new disagreement and on one that went away, so the list stays exact."""


@pytest.mark.parametrize('provider', PROBED)
def test_profile_agrees_with_probe(
    provider: ProviderName,
    api_keys: dict[str, str],  # noqa: F811
    bedrock_provider: BedrockProvider,
):
    if not is_provider_available(provider):  # pragma: no cover
        pytest.skip(f'{provider} is not installed')
    # Only the profile is read, so xAI and Google Cloud get providers of their own instead of the fixtures, which replay
    # a cassette and need a project.
    xai_provider = XaiProvider(api_key='test') if provider == 'xai' else None
    vertex_provider = _vertex_provider('pydantic-ai') if provider.startswith('google_vertex') else None
    profile = create_model(
        provider, api_keys, bedrock_provider, xai_provider, vertex_provider, model_name=PROBE_MODELS[provider]
    ).profile
    support = load_support()
    disagreements: dict[str, str] = {}
    for path in ('user_prompt', 'tool_return'):
        for fmt in FORMATS:
            outcome = support.get(_support_key(provider, path), {}).get(fmt.file)
            if outcome is None or outcome == 'ignored':
                continue
            file: SendableFile = _file(fmt)
            judged_unreadable = unsupported_file_input(file, profile) is not None
            if judged_unreadable != (outcome != 'read'):
                disagreements[fmt.file] = f'{path}: probe {outcome}, profile says unreadable={judged_unreadable}'
    assert set(disagreements) == KNOWN_DISAGREEMENTS.get(provider, set()), disagreements


CONFIG_LABELS: dict[ProviderName, str] = {
    'anthropic': 'Anthropic',
    'bedrock_claude': 'Bedrock, Claude',
    'bedrock_nova': 'Bedrock, Nova',
    'google_gemini3': 'Google, Gemini API',
    'google_interactions': 'Google, Gemini API (Interactions)',
    'google_vertex': 'Google, Vertex AI',
    'google_vertex_interactions': 'Google, Vertex AI (Interactions)',
    'groq': 'Groq',
    'mistral': 'Mistral',
    'openai_chat': 'OpenAI, Chat Completions',
    'openai_responses': 'OpenAI, Responses',
    'xai': 'xAI',
}
KIND_COLUMNS: tuple[tuple[Kind, str], ...] = (
    ('image', 'Images'),
    ('audio', 'Audio'),
    ('video', 'Video'),
    ('document', 'Documents'),
)
FORMAT_NAMES = {
    'jpg': 'JPEG',
    'webp': 'WebP',
    'opus': 'Opus',
    'mov': 'MOV',
    'webm': 'WebM',
    'mkv': 'MKV',
    'md': 'Markdown',
}
DOCS_PAGE = Path(__file__).parents[2] / 'docs/input.md'
TABLE_START = '<!-- file-format-support: generated by tests/models/test_file_format_support.py -->'
TABLE_END = '<!-- /file-format-support -->'


def _format_name(fmt: Format) -> str:
    extension = fmt.file.rsplit('.', 1)[1]
    return FORMAT_NAMES.get(extension, extension.upper())


def _read_list(formats: list[Format]) -> str:
    return ', '.join(_format_name(fmt) for fmt in formats) or '--'


def render_support_table(support: dict[str, dict[str, Outcome]]) -> str:
    """The support table in `docs/input.md`: what each model read in a user prompt, and how tool results differ."""
    lines = [
        f'| Provider and API | {" | ".join(title for _, title in KIND_COLUMNS)} | In tool results |',
        '|' + '---|' * (len(KIND_COLUMNS) + 2),
    ]
    for provider in sorted(PROBE_MODELS, key=lambda p: CONFIG_LABELS[p]):
        prompt = support[_support_key(provider, 'user_prompt')]
        tool = support[_support_key(provider, 'tool_return')]
        cells = [
            _read_list([fmt for fmt in FORMATS if fmt.kind == kind and prompt[fmt.file] == 'read'])
            for kind, _ in KIND_COLUMNS
        ]
        only_prompt = [fmt for fmt in FORMATS if prompt[fmt.file] == 'read' and tool[fmt.file] != 'read']
        only_tool = [fmt for fmt in FORMATS if tool[fmt.file] == 'read' and prompt[fmt.file] != 'read']
        differences = [
            *([f'not {_read_list(only_prompt)}'] if only_prompt else []),
            *([f'also {_read_list(only_tool)}'] if only_tool else []),
        ]
        # The page names models by alias, so the row names the provider and API; `PROBE_MODELS` has the model.
        lines.append(f'| {CONFIG_LABELS[provider]} | {" | ".join(cells)} | {"; ".join(differences) or "same"} |')
    return '\n'.join(lines)


def test_docs_table_is_current(request: pytest.FixtureRequest):
    page = DOCS_PAGE.read_text()
    start, end = page.index(TABLE_START) + len(TABLE_START), page.index(TABLE_END)
    table = '\n' + render_support_table(load_support()) + '\n'
    if _updates_results(request):  # pragma: no cover
        DOCS_PAGE.write_text(page[:start] + table + page[end:])
        return
    assert page[start:end] == table
