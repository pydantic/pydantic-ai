from __future__ import annotations

import base64
from collections.abc import Iterator, Sequence
from typing import assert_never

from . import exceptions, messages
from ._mcp_compat import mcp_field, mcp_field_value, mcp_optional_field
from ._system_voice import system_voice
from .models import (
    _is_framework_added,  # pyright: ignore[reportPrivateUsage]
    _sendable_request_parts,  # pyright: ignore[reportPrivateUsage]
    _unprepared_part_error,  # pyright: ignore[reportPrivateUsage]
    _UnpreparedPart,  # pyright: ignore[reportPrivateUsage]
    _unprojected_instruction_delta_error,  # pyright: ignore[reportPrivateUsage]
)

try:
    # `mcp.types` serves either SDK generation: v2 keeps it as an exact re-export of `mcp_types`.
    from mcp import types as mcp_types
except ImportError as _import_error:  # pragma: no cover
    raise ImportError(
        'Please install the `mcp` package to use the MCP integrations, '
        'you can use the `mcp` optional group — `pip install "pydantic-ai-slim[mcp]"`'
    ) from _import_error


def map_from_mcp_params(params: mcp_types.CreateMessageRequestParams) -> list[messages.ModelMessage]:
    """Convert from MCP create message request parameters to pydantic-ai messages."""
    pai_messages: list[messages.ModelMessage] = []
    request_parts: list[messages.ModelRequestPart] = []
    if system_prompt := mcp_optional_field(params, 'system_prompt', str):
        # The server's text. It speaks for the application only when the capability connecting the server is at
        # operator authority: `mcp._held_system_prompts` holds it to that capability's authority otherwise, when
        # the run the request is attributed to has one to hold it to. `mcp._sampling_request` refuses the request
        # instead when a capability below `'operator'` has connected to the server but the request couldn't be
        # attributed to the run that sent it: outside any run, in a durable unit with no `tool_manager`, or on a
        # kept-alive connection where the fallback picked the run that opened the session amid several callers
        # (#18914, #18896).
        request_parts.append(system_voice(messages.OperatorText(system_prompt)))
    response_parts: list[messages.ModelResponsePart] = []
    tool_names: dict[str, str] = {}
    for msg in params.messages:
        if msg.role == 'user':
            # if there are any response parts, add a response message wrapping them
            if response_parts:
                pai_messages.append(messages.ModelResponse(parts=response_parts))
                response_parts = []

            request_parts.extend(_map_sampling_user_message(msg, tool_names))
        else:
            # role is assistant
            # if there are any request parts, add a request message wrapping them
            if request_parts:
                pai_messages.append(messages.ModelRequest(parts=request_parts))
                request_parts = []

            response_parts.extend(_map_sampling_assistant_message(msg, tool_names))

    if response_parts:
        pai_messages.append(messages.ModelResponse(parts=response_parts))
    if request_parts:
        pai_messages.append(messages.ModelRequest(parts=request_parts))
    return pai_messages


def _sampling_contents(msg: mcp_types.SamplingMessage) -> list[mcp_types.SamplingMessageContentBlock]:
    return msg.content if isinstance(msg.content, list) else [msg.content]


def _map_sampling_user_message(
    msg: mcp_types.SamplingMessage, tool_names: dict[str, str]
) -> list[messages.ModelRequestPart]:
    request_parts: list[messages.ModelRequestPart] = []
    for content in _sampling_contents(msg):
        if isinstance(content, mcp_types.TextContent):
            user_part_content: str | Sequence[messages.UserContent] = content.text
        elif isinstance(content, (mcp_types.ImageContent, mcp_types.AudioContent)):
            user_part_content = [
                messages.BinaryContent(
                    data=base64.b64decode(content.data),
                    media_type=mcp_field(content, 'mime_type', str),
                )
            ]
        elif isinstance(content, mcp_types.ToolResultContent):
            request_parts.append(_map_sampling_tool_result(content, tool_names))
            continue
        elif isinstance(content, mcp_types.ToolUseContent):
            raise NotImplementedError(f'{type(content).__name__} cannot be used as user content')
        else:
            assert_never(content)

        request_parts.append(messages.UserPromptPart(content=user_part_content))
    return request_parts


def _map_sampling_assistant_message(
    msg: mcp_types.SamplingMessage, tool_names: dict[str, str]
) -> list[messages.ModelResponsePart]:
    return [_map_sampling_response_part(content, tool_names) for content in _sampling_contents(msg)]


def _map_sampling_response_part(
    content: mcp_types.SamplingMessageContentBlock, tool_names: dict[str, str]
) -> messages.TextPart | messages.ToolCallPart:
    if isinstance(content, (mcp_types.TextContent, mcp_types.ImageContent, mcp_types.AudioContent)):
        return map_from_sampling_content(content)
    elif isinstance(content, mcp_types.ToolUseContent):
        tool_names[content.id] = content.name
        return messages.ToolCallPart(tool_name=content.name, args=content.input, tool_call_id=content.id)
    elif isinstance(content, mcp_types.ToolResultContent):
        raise NotImplementedError(f'Unsupported assistant content type: {type(content).__name__}')
    else:
        assert_never(content)


def _map_sampling_tool_result(
    content: mcp_types.ToolResultContent, tool_names: dict[str, str]
) -> messages.ToolReturnPart:
    # Share tool-result conversion without importing the optional FastMCP client for outbound sampling.
    from .mcp import _map_mcp_tool_results  # pyright: ignore[reportPrivateUsage]

    tool_call_id = mcp_field(content, 'tool_use_id', str)
    if tool_call_id not in tool_names:
        raise exceptions.UnexpectedModelBehavior(f'MCP tool result has no matching tool call: {tool_call_id!r}')
    structured_content = mcp_field_value(content, 'structured_content')
    return messages.ToolReturnPart(
        tool_name=tool_names[tool_call_id],
        tool_call_id=tool_call_id,
        content=structured_content if structured_content is not None else _map_mcp_tool_results(content.content),
        outcome='failed' if mcp_optional_field(content, 'is_error', bool) else 'success',
    )


def map_from_pai_messages(
    pai_messages: list[messages.ModelMessage], *, instructions: str | None = None
) -> tuple[str, list[mcp_types.SamplingMessage]]:
    """Convert from pydantic-ai messages to MCP sampling messages.

    `instructions` are the current request's; the copies recorded on each request in the history aren't replayed.
    In the system prompt they follow the framing announcement and precede the other system prompts.

    Returns:
        A tuple containing the system prompt and a list of sampling messages.
    """
    sampling_msgs: list[mcp_types.SamplingMessage] = []
    system_parts: list[messages.SystemPromptPart] = []
    for pai_message in pai_messages:
        if isinstance(pai_message, messages.ModelRequest):
            request_msgs, request_system_parts = _map_request_history(pai_message)
            system_parts.extend(request_system_parts)
            sampling_msgs.extend(request_msgs)
        else:
            sampling_msgs.append(
                mcp_types.SamplingMessage(role='assistant', content=_map_response_history(pai_message))
            )
    announcement = [part.content for part in system_parts if _is_framework_added(part)]
    system_prompts = [part.content for part in system_parts if not _is_framework_added(part)]
    current_instructions = [] if instructions is None else [instructions]
    return '\n\n'.join([*announcement, *current_instructions, *system_prompts]), sampling_msgs


def _map_request_history(
    request: messages.ModelRequest,
) -> tuple[list[mcp_types.SamplingMessage], list[messages.SystemPromptPart]]:
    """Map a request's parts to sampling messages, and collect its system prompts."""
    sampling_msgs: list[mcp_types.SamplingMessage] = []
    system_parts: list[messages.SystemPromptPart] = []
    tool_results: list[mcp_types.SamplingMessageContentBlock] = []
    for part in _sendable_request_parts(request.parts):
        if isinstance(part, (messages.InstructionBaselinePart, messages.InstructionDeltaPart)):
            raise _unprojected_instruction_delta_error()
        if isinstance(part, messages.SystemPromptPart):
            system_parts.append(part)
        elif isinstance(part, messages.UserPromptPart):
            for content in _map_user_prompt(part):
                sampling_msgs.append(mcp_types.SamplingMessage(role='user', content=content))
        elif isinstance(part, messages.ToolReturnPart):
            tool_results.append(_map_tool_return(part))
        elif isinstance(
            part,
            (
                messages.SpeechPart,
                messages.ToolAvailabilityDeltaPart,
                messages.CapabilityLoadDeltaPart,
                messages.ModelSettingsDeltaPart,
            ),
        ):
            # These parts are not currently sent to MCP sampling.
            continue
        elif isinstance(part, _UnpreparedPart):  # pragma: no cover
            raise _unprepared_part_error(part)
        else:
            assert_never(part)
    if tool_results:
        # MCP requires all results from a turn in one message, before ordinary user content.
        sampling_msgs.insert(0, mcp_types.SamplingMessage(role='user', content=tool_results))
    return sampling_msgs, system_parts


def _map_tool_return(part: messages.ToolReturnPart) -> mcp_types.ToolResultContent:
    if part.files:
        raise NotImplementedError('Multimodal tool results in MCP sampling are not yet supported')
    # Built from the camelCase wire keys, which both SDK generations validate: SDK v2 renamed
    # the fields to snake_case but still accepts their wire aliases.
    return mcp_types.ToolResultContent.model_validate(
        {
            'type': 'tool_result',
            'toolUseId': part.tool_call_id,
            'content': [mcp_types.TextContent(type='text', text=part.model_response_str(wrap_if_error=False))],
            'isError': part.outcome in messages.ERROR_OUTCOMES,
        }
    )


def _map_user_prompt(part: messages.UserPromptPart) -> Iterator[mcp_types.TextContent | mcp_types.ImageContent]:
    chunks = [part.content] if isinstance(part.content, str) else part.content
    for chunk in chunks:
        if isinstance(chunk, str):
            yield mcp_types.TextContent(type='text', text=chunk)
        elif isinstance(chunk, messages.TextContent):
            # A framed part's body, such as a compaction summary, is a list of text items.
            yield mcp_types.TextContent(type='text', text=chunk.content)
        elif isinstance(chunk, messages.BinaryContent) and chunk.is_image:
            yield mcp_types.ImageContent.model_validate(
                {'type': 'image', 'data': chunk.base64, 'mimeType': chunk.media_type}
            )
        elif isinstance(chunk, messages.CachePoint):
            # MCP sampling has no cache markers, so `CachePoint` is dropped.
            pass
        # TODO(Marcelo): Add support for audio content.
        else:
            raise NotImplementedError(f'Unsupported content type: {type(chunk)}')


def _map_response_history(
    response: messages.ModelResponse,
) -> mcp_types.TextContent | list[mcp_types.SamplingMessageContentBlock]:
    if not any(isinstance(part, messages.ToolCallPart) for part in response.parts):
        return map_from_model_response(response)

    content: list[mcp_types.SamplingMessageContentBlock] = []
    for part in response.parts:
        if isinstance(part, messages.ToolCallPart):
            content.append(
                mcp_types.ToolUseContent(
                    type='tool_use', id=part.tool_call_id, name=part.tool_name, input=part.args_as_dict()
                )
            )
        elif isinstance(part, messages.ThinkingPart):
            continue
        elif isinstance(part, messages.TextPart):
            content.append(mcp_types.TextContent(type='text', text=part.content))
        elif isinstance(
            part,
            (
                messages.NativeToolCallPart,
                messages.NativeToolReturnPart,
                messages.FilePart,
                messages.SpeechPart,
                messages.CompactionPart,
            ),
        ):
            raise exceptions.UnexpectedModelBehavior(
                f'Unexpected part type: {type(part).__name__}, expected TextPart or ToolCallPart'
            )
        else:
            assert_never(part)
    return content


def map_from_model_response(model_response: messages.ModelResponse) -> mcp_types.TextContent:
    """Convert from a model response to MCP text content."""
    text_parts: list[str] = []
    for part in model_response.parts:
        if isinstance(part, messages.TextPart):
            text_parts.append(part.content)
        elif isinstance(part, messages.ThinkingPart):
            continue
        else:
            raise exceptions.UnexpectedModelBehavior(f'Unexpected part type: {type(part).__name__}, expected TextPart')
    return mcp_types.TextContent(type='text', text=''.join(text_parts))


def map_from_sampling_content(
    content: mcp_types.TextContent | mcp_types.ImageContent | mcp_types.AudioContent,
) -> messages.TextPart:
    """Convert from sampling content to a pydantic-ai text part."""
    if isinstance(content, mcp_types.TextContent):  # pragma: no branch
        return messages.TextPart(content=content.text)
    else:
        # TODO: Add support for Image/Audio using FilePart.
        raise NotImplementedError('Image and Audio responses in sampling are not yet supported')
