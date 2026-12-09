"""A conversation reloaded after a summary continues the prompt-cache prefix its last request sent."""

from __future__ import annotations

import pytest

from pydantic_ai import Conversation
from pydantic_ai.conversation_store import InMemoryConversationStore
from pydantic_ai.messages import CompactionPart

from ...cassette_utils import classify_prefix_pair
from ...conftest import try_import
from ...function_model_prefix import (
    RequestRecorder,
    _content_blocks,  # pyright: ignore[reportPrivateUsage]
    patch_models,
    render_anthropic_bodies,
)
from .test_stored_summaries import _Chat  # pyright: ignore[reportPrivateUsage]

with try_import() as anthropic_imports:
    import anthropic  # noqa: F401  # pyright: ignore[reportUnusedImport]

pytestmark = pytest.mark.skipif(not anthropic_imports(), reason='the prefix is compared as an Anthropic request')


async def test_a_reloaded_summary_continues_the_last_request_prefix(monkeypatch: pytest.MonkeyPatch) -> None:
    """Run 1 summarizes and is saved; run 2 loads it, summarizes nothing, and extends run 1's request.

    Another agent builds up the history, so only run 1 and run 2 are recorded. The autouse guard pairs requests by
    their first message, whose model-invisible timestamp and run id the reload changes, so the check is made here.
    """
    store = InMemoryConversationStore()
    for turn in range(3):
        conversation = await store.load('chat') or Conversation(conversation_id='chat')
        await store.save(await _Chat().agent.run(f'question {turn}', conversation=conversation))

    chat = _Chat()
    recorder = RequestRecorder()
    patch_models(monkeypatch, recorder)
    for turn in (3, 4):
        await store.save(await chat.agent.run(f'question {turn}', conversation=await store.load('chat')))

    first, second = [request for request in recorder.requests if request.model is chat.agent.model]
    assert len(chat.prompts) == 1
    assert any(isinstance(part, CompactionPart) for message in first.messages for part in message.parts)
    assert [message.parts for message in second.messages[: len(first.messages)]] == [
        message.parts for message in first.messages
    ]
    earlier, later = render_anthropic_bodies([first, second])
    assert earlier is not None and later is not None
    assert classify_prefix_pair(_content_blocks(earlier), _content_blocks(later))[0] == 'extension'
