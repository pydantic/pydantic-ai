"""Which media types each provider reads, probed with one small file per type (#12052).

`test_probe` sends every file in `tests/assets/formats/` to each model in `test_multimodal_tool_returns.MODEL_CONFIGS`,
once in the user prompt and once as a tool result, and records what happened to it in `SUPPORT`:

- `read`: the answer names what the file shows, so the model read it;
- `ignored`: the request succeeded, but the answer doesn't name it;
- `rejected_by_provider`: the provider answered with an error;
- `rejected_by_adapter`: the model class refused it before sending, or can't send that type in a tool result.

The probe turns off the profile's own file-input flags, so a file reaches the adapter and the provider even where the
profile says the model can't read it; that's how the recordings can show the profile is wrong. Re-recording
(`--record-mode=rewrite --inline-snapshot=fix`) updates `SUPPORT` from what providers answer now.

`test_profile_agrees_with_probe` needs no recordings: for every probed case, `unsupported_file_input` with the
model's real profile says the file can't be read exactly where the probe saw it rejected, and says it can where the
probe saw it read. An `ignored` file isn't checked: the provider took it, so it isn't a request-breaking error.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import pytest

from pydantic_ai import BinaryContent
from pydantic_ai._file_input import SendableFile, unsupported_file_input
from pydantic_ai.direct import model_request
from pydantic_ai.exceptions import ModelHTTPError, UserError
from pydantic_ai.messages import ModelMessage, ModelRequest, ModelResponse, ToolCallPart, ToolReturnPart, UserPromptPart
from pydantic_ai.models import Model, ModelRequestParameters
from pydantic_ai.profiles import ModelProfile
from pydantic_ai.tools import ToolDefinition

from .._inline_snapshot import snapshot
from .test_multimodal_tool_returns import (
    PROVIDERS,
    ProviderName,
    api_keys,  # noqa: F401 (fixture)
    create_model,
    is_provider_available,
    vertex_provider,  # noqa: F401 (fixture)
)

pytestmark = [pytest.mark.vcr]

FORMATS_DIR = Path(__file__).parents[1] / 'assets/formats'

Kind = Literal['image', 'audio', 'video', 'document']


@dataclass(frozen=True)
class Format:
    file: str
    media_type: str
    kind: Kind
    shows: str
    """A word the answer names when the model read the file."""


FORMATS: tuple[Format, ...] = (
    Format('image.png', 'image/png', 'image', 'kiwi'),
    Format('image.jpg', 'image/jpeg', 'image', 'kiwi'),
    Format('image.gif', 'image/gif', 'image', 'kiwi'),
    Format('image.webp', 'image/webp', 'image', 'kiwi'),
    Format('image.heic', 'image/heic', 'image', 'kiwi'),
    Format('image.avif', 'image/avif', 'image', 'kiwi'),
    Format('image.bmp', 'image/bmp', 'image', 'kiwi'),
    Format('image.tiff', 'image/tiff', 'image', 'kiwi'),
    Format('audio.wav', 'audio/wav', 'audio', 'marcelo'),
    Format('audio.mp3', 'audio/mpeg', 'audio', 'marcelo'),
    Format('audio.flac', 'audio/flac', 'audio', 'marcelo'),
    Format('audio.ogg', 'audio/ogg', 'audio', 'marcelo'),
    Format('audio.opus', 'audio/opus', 'audio', 'marcelo'),
    Format('audio.aac', 'audio/aac', 'audio', 'marcelo'),
    Format('audio.m4a', 'audio/mp4', 'audio', 'marcelo'),
    Format('audio.aiff', 'audio/aiff', 'audio', 'marcelo'),
    Format('video.mp4', 'video/mp4', 'video', 'camera'),
    Format('video.mov', 'video/quicktime', 'video', 'camera'),
    Format('video.webm', 'video/webm', 'video', 'camera'),
    Format('video.mkv', 'video/x-matroska', 'video', 'camera'),
    Format('video.flv', 'video/x-flv', 'video', 'camera'),
    Format('video.mpeg', 'video/mpeg', 'video', 'camera'),
    Format('video.wmv', 'video/x-ms-wmv', 'video', 'camera'),
    Format('video.3gp', 'video/3gpp', 'video', 'camera'),
    Format('document.pdf', 'application/pdf', 'document', 'dummy'),
    Format('document.txt', 'text/plain', 'document', 'pineapple'),
    Format('document.md', 'text/markdown', 'document', 'pineapple'),
    Format('document.csv', 'text/csv', 'document', 'pineapple'),
    Format('document.html', 'text/html', 'document', 'pineapple'),
    Format(
        'document.docx',
        'application/vnd.openxmlformats-officedocument.wordprocessingml.document',
        'document',
        'pineapple',
    ),
    Format(
        'document.xlsx', 'application/vnd.openxmlformats-officedocument.spreadsheetml.sheet', 'document', 'pineapple'
    ),
    Format(
        'document.pptx',
        'application/vnd.openxmlformats-officedocument.presentationml.presentation',
        'document',
        'dummy',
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


SUPPORT: dict[str, dict[str, Outcome]] = snapshot({})
"""What `test_probe` recorded, by `<provider>/<path>` and file name."""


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


async def _probe(model: Model, path: FilePath, fmt: Format) -> Outcome:
    file = _file(fmt)
    # Core replaces a tool-returned file the adapter can't send with a note, so there's nothing to send.
    if path == 'tool_return' and unsupported_file_input(file, model.profile) is not None:
        return 'rejected_by_adapter'
    try:
        response = await model_request(
            model,
            _messages(path, file),
            model_request_parameters=ModelRequestParameters(function_tools=[GET_FILE]),
        )
    except ModelHTTPError:
        return 'rejected_by_provider'
    # Adapters refuse a type they can't encode with one of these; OpenAI Chat's audio mapping asserts the format.
    except (UserError, NotImplementedError, RuntimeError, AssertionError):
        return 'rejected_by_adapter'
    return 'read' if fmt.shows in (response.text or '').lower() else 'ignored'


def _support_key(provider: ProviderName, path: FilePath) -> str:
    return f'{provider}/{path}'


@pytest.mark.parametrize('path', ['user_prompt', 'tool_return'])
@pytest.mark.parametrize('provider', PROVIDERS)
async def test_probe(
    provider: ProviderName,
    path: FilePath,
    api_keys: dict[str, str],  # noqa: F811
    bedrock_provider: Any,
    xai_provider: Any,
    vertex_provider: Any,  # noqa: F811
    allow_model_requests: None,
):
    if not is_provider_available(provider):  # pragma: no cover
        pytest.skip(f'{provider} is not installed')
    model = create_model(provider, api_keys, bedrock_provider, xai_provider, vertex_provider, profile=probe_profile)
    outcomes = {fmt.file: await _probe(model, path, fmt) for fmt in FORMATS}
    assert outcomes == SUPPORT[_support_key(provider, path)]


@pytest.mark.parametrize('provider', PROVIDERS)
def test_profile_agrees_with_probe(
    provider: ProviderName,
    api_keys: dict[str, str],  # noqa: F811
    bedrock_provider: Any,
    xai_provider: Any,
    vertex_provider: Any,  # noqa: F811
):
    if not is_provider_available(provider):  # pragma: no cover
        pytest.skip(f'{provider} is not installed')
    profile = create_model(provider, api_keys, bedrock_provider, xai_provider, vertex_provider).profile
    disagreements: list[str] = []
    for path in ('user_prompt', 'tool_return'):
        for fmt in FORMATS:
            outcome = SUPPORT.get(_support_key(provider, path), {}).get(fmt.file)
            if outcome is None or outcome == 'ignored':
                continue
            file: SendableFile = _file(fmt)
            judged_unreadable = unsupported_file_input(file, profile) is not None
            if judged_unreadable != (outcome != 'read'):
                disagreements.append(f'{path} {fmt.file}: probe {outcome}, profile says unreadable={judged_unreadable}')
    assert disagreements == []
