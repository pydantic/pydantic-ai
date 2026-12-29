"""A mock Anthropic client for tests that only need to script its responses.

Kept out of `test_anthropic.py`, whose import costs seconds of collection, so a test module elsewhere can use the
mock without collecting the Anthropic suite.
"""

from __future__ import annotations as _annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from functools import cached_property
from typing import Any, cast

from ..conftest import raise_if_exception, try_import
from .mock_async_stream import MockAsyncStream

with try_import() as imports_successful:
    from anthropic import DEFAULT_TIMEOUT, NOT_GIVEN, AsyncAnthropic
    from anthropic.resources.beta import AsyncBeta
    from anthropic.types.beta import (
        BetaContentBlock,
        BetaMessage,
        BetaMessageTokensCount,
        BetaRawMessageStreamEvent,
        BetaUsage,
    )

    MockAnthropicMessage = BetaMessage | Exception
    MockRawMessageStreamEvent = BetaRawMessageStreamEvent | Exception
    # One call's worth of a multi-call stream mock: the events it yields, or the error
    # `create()` raises instead of returning a stream at all.
    MockRawMessageStream = Sequence[MockRawMessageStreamEvent] | Exception


@dataclass
class MockAnthropic:
    messages_: MockAnthropicMessage | Sequence[MockAnthropicMessage] | None = None
    stream: Sequence[MockRawMessageStreamEvent] | Sequence[MockRawMessageStream] | None = None
    index = 0
    chat_completion_kwargs: list[dict[str, Any]] = field(default_factory=list[dict[str, Any]])
    base_url: str = 'https://api.anthropic.com'
    default_headers: dict[str, str] = field(default_factory=dict[str, str])

    @property
    def timeout(self) -> Any:
        return DEFAULT_TIMEOUT

    @cached_property
    def beta(self) -> AsyncBeta:
        return cast(AsyncBeta, self)

    @cached_property
    def messages(self) -> Any:
        return type('Messages', (), {'create': self.messages_create, 'count_tokens': self.messages_count_tokens})

    @classmethod
    def create_mock(cls, messages_: MockAnthropicMessage | Sequence[MockAnthropicMessage]) -> AsyncAnthropic:
        return cast(AsyncAnthropic, cls(messages_=messages_))

    @classmethod
    def create_stream_mock(
        cls, stream: Sequence[MockRawMessageStreamEvent] | Sequence[MockRawMessageStream]
    ) -> AsyncAnthropic:
        return cast(AsyncAnthropic, cls(stream=stream))

    async def messages_create(
        self, *_args: Any, stream: bool = False, **kwargs: Any
    ) -> BetaMessage | MockAsyncStream[MockRawMessageStreamEvent]:
        self.chat_completion_kwargs.append({k: v for k, v in kwargs.items() if v is not NOT_GIVEN})

        if stream:
            assert self.stream is not None, 'you can only use `stream=True` if `stream` is provided'
            if isinstance(self.stream[0], Sequence | Exception):
                queued = self.stream[self.index]
                self.index += 1
                # The real SDK raises a request error out of `create()` itself, before any event is
                # iterated, so a queued exception has to surface here rather than from the stream.
                raise_if_exception(queued)
                return MockAsyncStream(iter(cast(list[MockRawMessageStreamEvent], queued)))
            response = MockAsyncStream(iter(cast(list[MockRawMessageStreamEvent], self.stream)))
            self.index += 1
            return response

        assert self.messages_ is not None, '`messages` must be provided'
        queued = self.messages_[self.index] if isinstance(self.messages_, Sequence) else self.messages_
        # Advance before raising, so a queued exception is consumed like any other queued response
        # and a retried request gets the next entry rather than the same failure again.
        self.index += 1
        raise_if_exception(queued)
        return cast(BetaMessage, queued)

    async def messages_count_tokens(self, *_args: Any, **kwargs: Any) -> BetaMessageTokensCount:
        # check if we are configured to raise an exception
        if self.messages_ is not None:
            raise_if_exception(self.messages_ if not isinstance(self.messages_, Sequence) else self.messages_[0])

        # record the kwargs used
        self.chat_completion_kwargs.append({k: v for k, v in kwargs.items() if v is not NOT_GIVEN})

        return BetaMessageTokensCount(input_tokens=10)


def completion_message(content: list[BetaContentBlock], usage: BetaUsage) -> BetaMessage:
    return BetaMessage(
        id='123',
        content=content,
        model='claude-3-5-haiku-123',
        role='assistant',
        stop_reason='end_turn',
        type='message',
        usage=usage,
    )


def get_mock_chat_completion_kwargs(async_anthropic: AsyncAnthropic) -> list[dict[str, Any]]:
    if isinstance(async_anthropic, MockAnthropic):
        return async_anthropic.chat_completion_kwargs
    else:  # pragma: no cover
        raise RuntimeError('Not a MockOpenAI instance')
