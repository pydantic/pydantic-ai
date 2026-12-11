"""Message histories and model functions shared by the step store tests."""

from __future__ import annotations

import json

from pydantic_ai.messages import (
    DocumentUrl,
    ImageUrl,
    ModelMessage,
    ModelMessagesTypeAdapter,
    ModelRequest,
    ModelResponse,
    TextPart,
    ToolCallPart,
    ToolReturnPart,
    UploadedFile,
    UserPromptPart,
)
from pydantic_ai.models.function import AgentInfo
from pydantic_ai_harness.media import MediaContext, SqliteMediaStore


class CountingMediaStore(SqliteMediaStore):
    """Counts the text parts the step store serializes, as each one at or over the threshold is put here."""

    puts = 0

    async def put(self, data: bytes, *, context: MediaContext = MediaContext()) -> str:
        self.puts += 1
        return await super().put(data, context=context)


def lookup_twice(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
    """A `FunctionModel` function: call `lookup` as `call-1`, again as `call-2` once `call-1` is answered, then finish."""
    if len(messages) == 1:
        return ModelResponse(parts=[ToolCallPart('lookup', {'q': 'x'}, tool_call_id='call-1')])
    if len(messages) == 3:
        return ModelResponse(parts=[ToolCallPart('lookup', {'q': 'y'}, tool_call_id='call-2')])
    return ModelResponse(parts=[TextPart('done')])


def growing_histories(turns: int) -> list[list[ModelMessage]]:
    """The history after each turn; each is a prefix of the next, as across a conversation's runs."""
    histories: list[list[ModelMessage]] = []
    history: list[ModelMessage] = []
    for turn in range(turns):
        history = [
            *history,
            ModelRequest(parts=[UserPromptPart(content=f'question {turn}')]),
            ModelResponse(parts=[TextPart(content=f'answer {turn}')]),
        ]
        histories.append(history)
    return histories


_LOCAL_IMAGE = ImageUrl('https://example.com/chart.png', force_download='allow-local', media_type='image/png')
_OTHER_FILES = (UploadedFile('file-1', 'openai'), DocumentUrl('s3://bucket/report.pdf'), DocumentUrl('gs://b/r.pdf'))


def tool_files_history() -> list[ModelMessage]:
    """Tool results holding files at the top level, in a list and nested, for the record-less loading tests."""
    return [
        ModelRequest(parts=[UserPromptPart(content='read it')]),
        ModelResponse(parts=[ToolCallPart(tool_name='read', tool_call_id=f'c{i}') for i in range(3)]),
        ModelRequest(
            parts=[
                ToolReturnPart(tool_name='read', content=_LOCAL_IMAGE, tool_call_id='c0'),
                ToolReturnPart(tool_name='read', content=[_LOCAL_IMAGE, *_OTHER_FILES], tool_call_id='c1'),
                ToolReturnPart(
                    tool_name='read', content={'outer': {'files': [_LOCAL_IMAGE, *_OTHER_FILES]}}, tool_call_id='c2'
                ),
            ]
        ),
    ]


def record_less_json(messages: list[ModelMessage]) -> str:
    """`messages` as JSON the way a version before v2.66.0 saved them: without the tool results' file records."""
    stored = json.loads(ModelMessagesTypeAdapter.dump_json(messages))
    for message in stored:
        for part in message['parts']:
            part.pop('content_file_digests', None)
            part.pop('file_positions', None)
    return json.dumps(stored)


def assert_record_less_tool_files_loaded(messages: list[ModelMessage]) -> None:
    """Check that `tool_files_history()`, saved without file records, loaded by the default rules.

    Only the HTTP(S) URL is rebuilt as a file, with `force_download` reset; the provider file URLs and the
    uploaded file come back as the mappings they were saved as. A file item never equals a dict, so comparing
    whole values also checks that those stayed dicts.
    """
    saved_others = json.loads(ModelMessagesTypeAdapter.dump_json(tool_files_history()))[-1]['parts'][1]['content'][1:]
    rebuilt = ImageUrl('https://example.com/chart.png', media_type='image/png', identifier=_LOCAL_IMAGE.identifier)
    request = messages[-1]
    assert isinstance(request, ModelRequest)
    top, listed, nested = (part.content for part in request.parts if isinstance(part, ToolReturnPart))
    assert isinstance(top, ImageUrl)
    assert top == rebuilt
    assert top.force_download is False
    assert listed == [rebuilt, *saved_others]
    assert nested == {'outer': {'files': [rebuilt, *saved_others]}}


def history_with_unordered_keys() -> list[ModelMessage]:
    """A tool call, its return and provider details whose dict keys aren't in sorted order."""
    return [
        ModelRequest(parts=[UserPromptPart(content='find shoes')]),
        ModelResponse(
            parts=[ToolCallPart('search', {'query': 'shoes', 'filters': {'zip': '10115', 'brand': 'x'}, 'limit': 5})],
            provider_details={'service_tier': 'default', 'finish_reason': 'tool_calls'},
        ),
        ModelRequest(parts=[ToolReturnPart('search', {'total': 1, 'items': [{'title': 'shoe', 'id': 7}]})]),
    ]
