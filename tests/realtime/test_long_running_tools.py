"""The instruction line that names a session's `long_running=True` tools, on the OpenAI-protocol realtime models.

OpenAI, Azure OpenAI (both session shapes), xAI and Eleven Realtime have no native way to mark a slow tool, so their
shared session config adds a line after the instructions naming the long-running tools. Gemini and ElevenLabs
Agents act on the annotation natively, and are tested in their own files.
"""

from __future__ import annotations as _annotations

from collections.abc import Callable
from typing import Any

import pytest

from pydantic_ai.realtime import RealtimeModelSettings
from pydantic_ai.settings import ToolOrOutput
from pydantic_ai.tools import ToolAnnotations, ToolDefinition

from ..conftest import try_import

with try_import() as imports_successful:
    from pydantic_ai.providers.azure import AzureProvider
    from pydantic_ai.providers.elevenlabs import ElevenLabsProvider
    from pydantic_ai.providers.xai import XaiProvider
    from pydantic_ai.realtime.azure import AzureRealtimeModel, AzureRealtimeModelSettings
    from pydantic_ai.realtime.elevenlabs import ElevenLabsRealtimeModel
    from pydantic_ai.realtime.openai import OpenAIRealtimeModel
    from pydantic_ai.realtime.xai import XaiRealtimeModel

pytestmark = pytest.mark.skipif(not imports_successful(), reason='realtime provider SDKs not installed')

_LONG_RUNNING_NOTE = (
    'These tools take a while to finish: `search_flights`. Before calling one of them, tell the user in one short '
    "sentence what you're doing. Call the other tools without announcing them."
)

SessionConfig = Callable[[str, list[ToolDefinition] | None, RealtimeModelSettings | None], dict[str, Any]]


def _openai(
    instructions: str, tools: list[ToolDefinition] | None, settings: RealtimeModelSettings | None
) -> dict[str, Any]:
    return OpenAIRealtimeModel('gpt-realtime')._session_config(instructions, tools, model_settings=settings)  # pyright: ignore[reportPrivateUsage]


def _azure(voice_live: bool) -> SessionConfig:
    def config(
        instructions: str, tools: list[ToolDefinition] | None, settings: RealtimeModelSettings | None
    ) -> dict[str, Any]:
        provider = AzureProvider(
            azure_endpoint='https://resource.services.ai.azure.com', api_version='2026-04-10', api_key='azure-key'
        )
        model_settings = AzureRealtimeModelSettings(azure_voice_live=voice_live, **(settings or {}))
        return AzureRealtimeModel('gpt-realtime', provider=provider)._session_config(  # pyright: ignore[reportPrivateUsage]
            instructions, tools, model_settings=model_settings
        )

    return config


def _xai(
    instructions: str, tools: list[ToolDefinition] | None, settings: RealtimeModelSettings | None
) -> dict[str, Any]:
    model = XaiRealtimeModel('grok-voice-latest', provider=XaiProvider(api_key='k'))
    return model._session_config(instructions, tools, model_settings=settings)  # pyright: ignore[reportPrivateUsage]


def _eleven(
    instructions: str, tools: list[ToolDefinition] | None, settings: RealtimeModelSettings | None
) -> dict[str, Any]:
    model = ElevenLabsRealtimeModel('eleven_realtime_v1_mini', provider=ElevenLabsProvider(api_key='k'))
    return model._session_config(instructions, tools, model_settings=settings)  # pyright: ignore[reportPrivateUsage]


SESSION_CONFIGS = [
    pytest.param(_openai, id='openai'),
    pytest.param(_azure(False), id='azure'),
    pytest.param(_azure(True), id='azure-voice-live'),
    pytest.param(_xai, id='xai'),
    pytest.param(_eleven, id='eleven-realtime'),
]


def _tool(name: str, annotations: ToolAnnotations | None = None) -> ToolDefinition:
    return ToolDefinition(name=name, parameters_json_schema={'type': 'object'}, annotations=annotations)


@pytest.mark.parametrize('session_config', SESSION_CONFIGS)
@pytest.mark.parametrize(
    'tools',
    [
        None,
        [_tool('get_time')],
        [_tool('get_time', ToolAnnotations()), _tool('search_flights', ToolAnnotations(long_running=False))],
        [_tool('get_time', ToolAnnotations(read_only=True))],
    ],
)
def test_instructions_unchanged_without_long_running_tools(
    session_config: SessionConfig, tools: list[ToolDefinition] | None
) -> None:
    """Only a tool that sets `long_running=True` adds to the instructions: sessions without one are as before."""
    assert session_config('Be nice', tools, None)['instructions'] == 'Be nice'


@pytest.mark.parametrize('session_config', SESSION_CONFIGS)
def test_instructions_name_the_long_running_tools(session_config: SessionConfig) -> None:
    tools = [_tool('get_time'), _tool('search_flights', ToolAnnotations(long_running=True))]
    assert session_config('Be nice', tools, None)['instructions'] == f'Be nice\n\n{_LONG_RUNNING_NOTE}'
    # With no instructions of the session's own, the note stands alone.
    assert session_config('', tools, None)['instructions'] == _LONG_RUNNING_NOTE
    # A tool the session doesn't advertise isn't named.
    settings = RealtimeModelSettings(tool_choice=ToolOrOutput(function_tools=['get_time']))
    assert session_config('Be nice', tools, settings)['instructions'] == 'Be nice'
