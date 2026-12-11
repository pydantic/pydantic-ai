"""The built-in `annotations` plugin: select words of an answer with the mouse, then react or reply to them.

The harness `Annotations` capability tells the model. This plugin owns the selection prompt and the pending store: while
a turn runs, a note reaches the turn's next model request; when idle, it waits for the next turn and never starts one.
"""

from __future__ import annotations

import re
from collections.abc import Sequence

import anyio

from pydantic_ai.capabilities import AgentCapability
from pydantic_ai.exceptions import UserError
from pydantic_ai.messages import ModelMessage, ModelRequest, ModelResponse, TextPart
from pydantic_ai.tools import RunContext
from pydantic_ai_harness.annotations import Annotation, Annotations, QuotePart, QuoteTarget
from pydantic_ai_pax.builtin_plugins.annotations.store import PendingAnnotationStore
from pydantic_ai_pax.plugins import (
    ConversationChanged,
    ConversationDeleted,
    DepsT,
    NoSettings,
    Plugin,
    PluginHost,
    SessionStart,
    TranscriptSelection,
    TurnEnd,
)
from pydantic_ai_pax.ui.prompt.line_input import read_line
from pydantic_ai_pax.ui.rendering.status import StatusSegment
from pydantic_ai_pax.ui.rendering.tool_output import terminal_text

_REACTIONS = {'+': 'thumbs_up', '-': 'thumbs_down', '?': 'question'}
_SHORTCODE = re.compile(r':([a-z0-9_]+):?')
_ID = re.compile(r'q(\d+)')


def parse_answer(answer: str) -> tuple[str | None, str | None]:
    """The reaction name and the reply an answer to the selection prompt means; only one is set, or neither."""
    answer = answer.strip()
    if reaction := _REACTIONS.get(answer):
        return reaction, None
    if shortcode := _SHORTCODE.fullmatch(answer):
        return shortcode[1], None
    return None, answer or None


def _delivered(messages: Sequence[ModelMessage]) -> set[str]:
    return {
        part.id
        for message in messages
        if isinstance(message, ModelRequest)
        for part in message.parts
        if isinstance(part, QuotePart)
    }


class AnnotationsPlugin(Plugin[NoSettings, DepsT]):
    """React or reply to words selected in the transcript; the note rides the model's next request."""

    def __init__(self, host: PluginHost[DepsT], settings: NoSettings) -> None:
        super().__init__(host, settings)
        database = host.settings_database
        self._store = None if database is None else PendingAnnotationStore(database.with_name('sessions.db'))
        self._counts: dict[str, int] = {}
        """How many notes each conversation holds, so the status row reads it without the database."""
        self._asking = anyio.Lock()
        self._last_id: dict[str, int] = {}

    def get_capabilities(self) -> Sequence[AgentCapability[DepsT]]:
        return () if self._store is None else (Annotations(pending=self._pending),)

    def get_status_segments(self) -> Sequence[StatusSegment]:
        return (self._status_segment,)

    async def on_session_start(self, event: SessionStart) -> None:
        await self._recount(self.host.conversation.conversation_id)

    async def on_conversation_changed(self, event: ConversationChanged) -> None:
        await self._recount(event.conversation_id)

    async def on_conversation_deleted(self, event: ConversationDeleted) -> None:
        if self._store is not None:
            await self._store.delete(event.conversation_id)
        self._counts.pop(event.conversation_id, None)
        self._last_id.pop(event.conversation_id, None)

    async def on_turn_end(self, event: TurnEnd) -> None:
        if self._store is None:
            return
        conversation_id = self.host.conversation.conversation_id
        await self._settle(conversation_id, self.host.conversation.messages)

    async def on_transcript_selection(self, event: TranscriptSelection) -> None:
        if self._store is None:
            return
        shown = ' '.join(terminal_text(event.text).split())
        shown_chars = 40
        quote = shown if len(shown) <= shown_chars else shown[: shown_chars - 1] + '…'
        async with self._asking:
            async with self.host.full_screen():
                answer = await read_line(f'"{quote}"  + - ? :name react, or type a reply: ', console=self.host.console)
            reaction, reply = parse_answer(answer or '')
            if reaction is None and reply is None:
                return
            conversation = self.host.conversation
            conversation_id = conversation.conversation_id
            # The transcript lists the running turn's responses too, which the saved history lacks.
            responses: list[ModelResponse] = []
            for block in self.host.transcript_blocks():
                if block.response.run_id == event.block.response.run_id and all(
                    block.response is not r for r in responses
                ):
                    responses.append(block.response)
            annotation = Annotation(
                id=await self._next_id(conversation_id, conversation.messages),
                quote=event.text,
                reaction=reaction,
                reply=reply,
                target=QuoteTarget(
                    run_id=event.block.response.run_id,
                    response_index=next((i for i, seen in enumerate(responses) if seen is event.block.response), 0),
                    part_index=event.block.part_index,
                    start=event.start,
                    end=event.end,
                ),
            )
            await self._store.add(conversation_id, annotation)
            await self._recount(conversation_id)
        self.host.info(
            f'Saved your {"reaction" if reply is None else "reply"}. The model gets it with its next request.'
        )

    async def _pending(self, ctx: RunContext[DepsT]) -> list[Annotation]:
        """What the model has not seen: the saved notes whose quote is still in the history and not yet in it."""
        assert self._store is not None
        conversation_id = ctx.conversation_id or self.host.conversation.conversation_id
        try:
            return await self._settle(conversation_id, ctx.messages)
        except UserError as exc:
            # Raising would fail every request of the conversation, with or without notes, while the store is down.
            self.host.warn(f'Pending notes not delivered. {exc}')
            return []

    async def _settle(self, conversation_id: str, messages: Sequence[ModelMessage]) -> list[Annotation]:
        """Drop the notes the saved history holds and those quoting text no longer there; return those still to send."""
        assert self._store is not None
        delivered = _delivered(messages)
        # A note in the running turn's history is only held back: the row goes once the saved history holds it too,
        # so an exit before the turn is saved leaves the note pending for the resumed conversation.
        saved = _delivered(self.host.conversation.messages)
        texts = [
            (message.run_id, part.content)
            for message in messages
            if isinstance(message, ModelResponse)
            for part in message.parts
            if isinstance(part, TextPart)
        ]
        waiting: list[Annotation] = []
        done: list[str] = []
        cut = 0
        for annotation in await self._store.pending(conversation_id):
            if annotation.id in delivered:
                if annotation.id in saved:
                    done.append(annotation.id)
            elif not any(
                annotation.quote in text
                # A rewind cuts whole runs, so a note holds only while the run it quotes does.
                for run_id, text in texts
                if annotation.target is None or annotation.target.run_id in (None, run_id)
            ):
                done.append(annotation.id)
                cut += 1
            else:
                waiting.append(annotation)
        if done:
            await self._store.remove(conversation_id, done)
            self._counts[conversation_id] = len(waiting)
        if cut:
            self.host.warn(
                f'Dropped {cut} pending note{"s" if cut != 1 else ""}: the text {"it quotes is" if cut == 1 else "they quote is"} '
                'no longer in the conversation.'
            )
        return waiting

    async def _next_id(self, conversation_id: str, messages: Sequence[ModelMessage]) -> str:
        assert self._store is not None
        taken = [*_delivered(messages), *(annotation.id for annotation in await self._store.pending(conversation_id))]
        # A note sent into the running turn leaves the store once a later request holds it, and the saved history
        # holds it only after the turn: ids handed out are remembered, or a reused id would be dropped as delivered.
        highest = max((int(m[1]) for id_ in taken if (m := _ID.fullmatch(id_))), default=0)
        next_id = max(highest, self._last_id.get(conversation_id, 0)) + 1
        self._last_id[conversation_id] = next_id
        return f'q{next_id}'

    async def _recount(self, conversation_id: str) -> None:
        if self._store is None:
            return
        try:
            self._counts[conversation_id] = len(await self._store.pending(conversation_id))
        except UserError as exc:
            # Raising would fail the plugin's load at session start, and every later session's.
            self.host.warn(f'Pending notes not read. {exc}')

    def _status_segment(self) -> str:
        count = self._counts.get(self.host.conversation.conversation_id, 0)
        return f'{count} pending note{"s" if count != 1 else ""}' if count else ''
