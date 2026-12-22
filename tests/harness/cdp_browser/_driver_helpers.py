"""Fake models and page snapshots shared by the `browser_drive` tests."""

from __future__ import annotations

from collections.abc import Callable

from pydantic_ai import AgentRunResult
from pydantic_ai.messages import (
    ModelMessage,
    ModelRequest,
    ModelResponse,
    StructuredContent,
    TextPart,
    ToolCallPart,
    ToolReturnPart,
    UserPromptPart,
)
from pydantic_ai.models.function import AgentInfo, FunctionModel

Respond = Callable[[list[ModelMessage], AgentInfo], ModelResponse]


def choice_model(
    picks: list[str],
    *,
    probabilities: list[dict[str, float] | None] | None = None,
) -> FunctionModel:
    """Fake decision model returning scripted `Choices` picks with optional probability distributions."""
    return FunctionModel(choice_responses(picks, probabilities=probabilities))


def choice_responses(picks: list[str], *, probabilities: list[dict[str, float] | None] | None = None) -> Respond:
    """The responses of `choice_model`, for a test that wraps them."""
    idx = 0

    def respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        nonlocal idx
        tool = info.output_tools[0]
        pick = picks[min(idx, len(picks) - 1)]
        probs = probabilities[idx] if probabilities and idx < len(probabilities) else None
        idx += 1
        details: dict[str, object] | None = {'probabilities': {'response': probs}} if probs is not None else None
        return ModelResponse(
            parts=[ToolCallPart(tool_name=tool.name, args={'response': pick})],
            provider_details=details,
        )

    return respond


def text_entry_model(text: str, *, press_enter: bool = False) -> FunctionModel:
    """Fake language model answering `_TextEntry` output tool calls."""

    def respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        tool = info.output_tools[0]
        return ModelResponse(parts=[ToolCallPart(tool_name=tool.name, args={'text': text, 'press_enter': press_enter})])

    return FunctionModel(respond)


def outer_agent_model(goal: str, *, url: str | None = None, max_steps: int | None = None) -> FunctionModel:
    """Outer agent that calls `browser_drive` once and echoes the returned report."""
    return FunctionModel(outer_agent_responses(goal, url=url, max_steps=max_steps))


def outer_agent_responses(goal: str, *, url: str | None = None, max_steps: int | None = None) -> Respond:
    """The responses of `outer_agent_model`, for a test that wraps them."""
    called = False

    def respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        nonlocal called
        if not called:
            called = True
            args: dict[str, object] = {'goal': goal}
            if url is not None:
                args['url'] = url
            if max_steps is not None:
                args['max_steps'] = max_steps
            return ModelResponse(parts=[ToolCallPart(tool_name='browser_drive', args=args)])
        return ModelResponse(parts=[TextPart(content='finished')])

    return respond


def base_snapshot(
    *,
    url: str = 'https://example.com/',
    title: str = 'Example',
    text: str = 'Welcome',
    elements: list[dict[str, object]] | None = None,
    can_scroll_down: bool = False,
    can_scroll_up: bool = False,
    typing: bool = False,
) -> dict[str, object]:
    return {
        'url': url,
        'title': title,
        'text': text,
        'elements': elements or [],
        'omitted': 0,
        'readyState': 'complete',
        'quietFor': 1000.0,
        'busy': False,
        'canScrollDown': can_scroll_down,
        'canScrollUp': can_scroll_up,
        'typing': typing,
    }


def drive_report(result: AgentRunResult[str]) -> str:
    [report] = [
        str(part.content)
        for msg in result.all_messages()
        for part in msg.parts
        if isinstance(part, ToolReturnPart) and part.tool_name == 'browser_drive'
    ]
    return report


def page_state(messages: list[ModelMessage]) -> StructuredContent:
    """The one `<page_state>` item in the prompt of a decision, text or tiebreak run."""
    [state] = [
        item
        for message in messages
        if isinstance(message, ModelRequest)
        for part in message.parts
        if isinstance(part, UserPromptPart) and not isinstance(part.content, str)
        for item in part.content
        if isinstance(item, StructuredContent) and item.tag == 'page_state'
    ]
    return state
