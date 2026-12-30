"""Shared reading for other agents' JSON Lines transcripts, and the history they become.

Claude Code and Codex write one JSON object per line. `HistoryBuilder` groups their parts into
alternating requests and responses; core's `repair_messages` then pairs every tool call with a result.

Content the other agent's harness added on the user's channel, rather than its user, is imported as the data
parts of `imported_parts`, with an `ImportedSource` and so no authority. Sessions saved before those parts
carry it as `imported_context`, which `is_imported_context` still recognizes and `with_imported_parts` converts.

A summary the other agent wrote when it compacted its conversation is imported as `imported_summary`,
stored as Pax's own compaction stores its summaries.
"""

from __future__ import annotations

import json
import os
import re
from collections.abc import Callable, Iterator, Sequence
from dataclasses import dataclass, field, replace
from datetime import UTC, datetime
from itertools import islice
from pathlib import Path
from typing import Literal, TypeGuard, cast
from uuid import UUID, uuid5

from pydantic_ai.messages import (
    CapabilityPart,
    CompactionPart,
    ModelMessage,
    ModelRequest,
    ModelRequestPart,
    ModelResponse,
    ModelResponsePart,
    TextContent,
    TextPart,
    ToolCallPart,
    ToolReturnContent,
    ToolReturnPart,
    UserContent,
    UserPromptPart,
    repair_messages,
)
from pydantic_ai.usage import RequestUsage
from pydantic_ai_harness.compaction._summary import SUMMARY_METADATA_KEY, SUMMARY_TIME_METADATA_KEY
from pydantic_ai_harness.sub_agents import DelegationTask, TaskOutputPart, is_task_report
from pydantic_ai_pax.runtime.imported_parts import (
    CLAUDE_CODE,
    ClaudeCodeNoticePart,
    ImportedPart,
    ImportNotePart,
    claude_code_attachment,
    claude_code_meta,
    claude_code_queued,
    codex_part,
    import_note,
)

JsonObject = dict[str, object]

HEAD_LINES = 200
"""How many lines a listing reads from the top of a transcript for its directory and first prompt."""

TAIL_BYTES = 1 << 20
"""How much a listing reads from the end of a transcript for metadata the other agent appends as it goes."""

IMPORTED_CONTEXT_ORIGIN = 'pydantic-ai-harness.imported-context'
"""The `origin` of the `TextContent` that carries context in a `UserPromptPart`: Pax's own, and imports saved before `imported_parts`.

Under the harness prefix, so compaction treats it as harness data rather than as something the user typed.
"""

_RECORDS = UUID('c2f5b1d4-6a3e-4f08-9b7d-1e8a5c3f0d62')
"""Derives the record ID of an imported capability part from its session and position."""


@dataclass(frozen=True, kw_only=True)
class Header:
    """What the browser shows for a transcript, read from its first lines."""

    native_id: str
    """The session ID the other agent uses."""
    cwd: str
    title: str
    named: bool = False
    """Whether `title` is a name the other agent gave the session, rather than its first prompt."""
    listed: bool = True
    """Whether the browser lists the session; one it does not, such as a script's, can still be imported by ID."""


def records(path: Path, *, limit: int | None = None) -> Iterator[JsonObject]:
    """The file's JSON objects, skipping lines in a shape this version cannot parse."""
    with path.open(encoding='utf-8', errors='replace') as lines:
        for line in islice(lines, limit):
            try:
                value: object = json.loads(line)
            except ValueError:
                continue
            if isinstance(value, dict):
                yield cast(JsonObject, value)


def tail_records(path: Path, *, containing: bytes = b'', size: int = TAIL_BYTES) -> list[JsonObject]:
    """The JSON objects in the last `size` bytes of the file, skipping the line the cut lands in.

    Only lines `containing` the given bytes are parsed, so a caller after a few entries skips large payloads.
    """
    with path.open('rb') as file:
        start = max(file.seek(0, os.SEEK_END) - size, 0)
        file.seek(start)
        lines = file.read().split(b'\n')
    objects: list[JsonObject] = []
    for line in lines[1:] if start else lines:
        if containing not in line:
            continue
        try:
            value: object = json.loads(line)
        except ValueError:
            continue
        if isinstance(value, dict):
            objects.append(cast(JsonObject, value))
    return objects


def text(value: object) -> str:
    """A JSON string, or empty for anything else."""
    return value if isinstance(value, str) else ''


def number(value: object) -> int:
    """A JSON integer, or zero for anything else."""
    return value if isinstance(value, int) else 0


def obj(value: object) -> JsonObject:
    """A JSON object, or empty for anything else."""
    return cast(JsonObject, value) if isinstance(value, dict) else {}


def objects(value: object) -> list[JsonObject]:
    """The objects in a JSON array, or none for anything else."""
    if not isinstance(value, list):
        return []
    return [cast(JsonObject, item) for item in cast(list[object], value) if isinstance(item, dict)]


def timestamp(value: object) -> datetime:
    """An ISO 8601 time in UTC, or now when the transcript has none."""
    try:
        return datetime.fromisoformat(text(value)).astimezone(UTC)
    except ValueError:
        return datetime.now(UTC)


def title_text(value: str, *, limit: int | None = 100) -> str:
    """One line of printable text for a browser card."""
    return ' '.join(''.join(c for c in value if c.isprintable() or c.isspace()).split())[:limit]


def imported_context(
    content: str, *, source: str, kind: str, files: Sequence[UserContent] = (), at: datetime
) -> UserPromptPart:
    """Context `source` added on the user's channel, as a prompt tagged with metadata the model never sees.

    A prompt the user typed that Codex's compaction kept, which stays the user's, and what Pax's own commands saved
    this way before they had parts of their own. What another harness added to a session Pax imports is a part from
    `imported_parts`, which has an `ImportedSource` and so no authority.
    """
    metadata = {'origin': IMPORTED_CONTEXT_ORIGIN, 'source': source, 'kind': kind}
    return UserPromptPart([TextContent(content, metadata=metadata), *files], timestamp=at)


def imported_summary(content: str, *, source: str, at: datetime) -> CompactionPart:
    """The summary `source` wrote when it compacted its conversation, stored as `SummarizingCompaction` stores its own.

    Marked as a summary, so Pax's compaction builds on it rather than summarizing it again, and with its
    `origin` and `source` as `imported_context` has them, so it stays recognizable as the other agent's.
    """
    metadata = {
        SUMMARY_METADATA_KEY: True,
        SUMMARY_TIME_METADATA_KEY: at.isoformat(),
        'origin': IMPORTED_CONTEXT_ORIGIN,
        'source': source,
    }
    return CompactionPart(content, metadata=metadata)


_IDENTIFIER = re.compile(r'[A-Za-z0-9_.:-]{1,128}')
"""The characters of a plain identifier, as core's capability part notes allow."""


def plain_identifier(value: str) -> str | None:
    """`value` if it is a plain identifier, else `None`.

    Pax's notes speak in the application's voice, so a value read from a session file, which anyone may have
    written, goes into one only as an identifier, never as text.
    """
    return value if _IDENTIFIER.fullmatch(value) else None


def framed(
    history: Sequence[ModelMessage],
    *,
    scope: str,
    opening: str,
    closing: str,
    listing: ImportedPart[str | Sequence[UserContent]] | None = None,
) -> list[ModelMessage]:
    """`history` between Pax's notes on the change of harness, or nothing when there is no history.

    `listing` is data from the session that goes right after the closing note, which may not carry it.
    Its capability parts get record IDs derived from `scope`, the session they are from and their position, so
    importing a session again gives the same history, which Pax compares to tell whether it changed.
    """
    built = list(history)
    if not built:
        return []
    first = built[0]
    start = import_note(opening, moment='start', at=first.timestamp or timestamp(None))
    end = import_note(closing, moment='end', at=built[-1].timestamp or timestamp(None))
    if isinstance(first, ModelRequest):
        built[0] = replace(first, parts=[start, *first.parts])
    else:
        built.insert(0, ModelRequest(parts=[start], timestamp=start.timestamp))
    ending: list[ModelRequestPart] = [end] if listing is None else [end, replace(listing, timestamp=end.timestamp)]
    if isinstance(last := built[-1], ModelRequest):
        built[-1] = replace(last, parts=[*last.parts, *ending])
    else:
        built.append(ModelRequest(parts=ending, timestamp=end.timestamp))
    return _with_record_ids(built, scope)


def _with_record_ids(built: list[ModelMessage], scope: str) -> list[ModelMessage]:
    for index, message in enumerate(built):
        if isinstance(message, ModelRequest):
            message.parts = [
                replace(part, record_id=str(uuid5(_RECORDS, f'{scope}:{index}:{position}')))
                if isinstance(part, CapabilityPart)
                else part
                for position, part in enumerate(message.parts)
            ]
    return built


def final_answer(history: Sequence[ModelMessage]) -> str | None:
    """The text of the reply that ends `history`, or `None` when it ends on work not yet answered, or a call."""
    last = history[-1] if history else None
    if not isinstance(last, ModelResponse) or last.tool_calls:
        return None
    return '\n\n'.join(part.content for part in last.parts if isinstance(part, TextPart))


@dataclass(frozen=True, kw_only=True)
class ImportedFraming:
    """How Pax frames sessions imported from another agent's harness, and its sub-agents as tasks."""

    harness: str
    """The harness's name, such as `Codex`."""
    opening: str
    """The opening note, with `{subject}` and `{source}` to fill in."""
    closing: str
    stopped: str
    """The output of a sub-agent that never finished."""

    def source(self, session_id: str) -> str:
        """The session as an opening note names it, or generically when its ID is not a plain identifier."""
        safe_id = plain_identifier(session_id)
        return f'{self.harness} session {safe_id}' if safe_id else f'a {self.harness} session'

    def task(
        self,
        task: DelegationTask,
        *,
        session_id: str,
        name: str,
        entries: Sequence[JsonObject],
        history: Sequence[ModelMessage],
        output: str | None,
    ) -> DelegationTask:
        """Sub-agent `name`'s `task`, finished with its framed `history`, its `output`, and the times of its `entries`.

        One without output was stopped before it reported, when the session ended or was imported mid-run: it is
        `cancelled`, but still delivered, so opening the session starts no turn of its own; the closing note tells
        the parent.
        """
        safe_name = plain_identifier(name)
        subject = (
            f'This sub-agent conversation ({safe_name})' if safe_name else f'This {self.harness} sub-agent conversation'
        )
        opening = self.opening.format(subject=subject, source=self.source(session_id))
        times = [timestamp(entry.get('timestamp')) for entry in entries if entry.get('timestamp')]
        return replace(
            task,
            messages=framed(history, scope=task.id, opening=opening, closing=self.closing),
            output=self.stopped if output is None else output,
            outcome='cancelled' if output is None else task.outcome,
            started_at=times[0].timestamp() if times else task.started_at,
            finished_at=times[-1].timestamp() if times else None,
        )


def next_task_report(task: DelegationTask, output: str, reports: dict[str, int], *, at: datetime) -> TaskOutputPart:
    """`task`'s report of `output` at `at`, its generation counted in `reports`, by task ID."""
    reports[task.id] = generation = reports.get(task.id, 0) + 1
    return replace(replace(task, output=output, generation=generation).report(), timestamp=at)


def is_typed_prompt(part: ModelRequestPart) -> TypeGuard[UserPromptPart]:
    """Whether `part` is a prompt the user typed, not a task's report or context another agent's harness added."""
    return isinstance(part, UserPromptPart) and not is_task_report(part) and not is_imported_context(part)


def is_imported_context(part: ModelRequestPart) -> bool:
    """Whether `part` is context an import added, rather than something the user typed: a part from `imported_parts`, or `imported_context`."""
    return imported_kind(part) is not None


def imported_kind(part: ModelRequestPart) -> str | None:
    """What the import's context is, such as an attachment type, or `None` for any other part.

    `import_start` and `import_end` are Pax's notes on the change of harness, and `compaction` its note on
    where the other harness compacted the history.
    """
    if isinstance(part, ImportNotePart):
        return part.moment if part.moment == 'compaction' else f'import_{part.moment}'
    if isinstance(part, ImportedPart):
        # The harness's own name for it where it gave one, else what its class stands for, such as `command`.
        return part.type or part.kind.rpartition('.')[2]
    # Saved before `imported_parts`, or Pax's own.
    saved = _saved_context(part)
    return None if saved is None else text(saved.metadata.get('kind'))


@dataclass(frozen=True, kw_only=True)
class _SavedContext:
    content: str
    metadata: dict[str, object]
    files: Sequence[UserContent]


def _saved_context(part: ModelRequestPart) -> _SavedContext | None:
    """The text, metadata and files of `imported_context`, or `None` for any other part."""
    if not isinstance(part, UserPromptPart) or isinstance(part.content, str) or not part.content:
        return None
    first, *files = part.content
    if not isinstance(first, TextContent):
        return None
    raw: object = first.metadata
    if not isinstance(raw, dict):
        return None
    metadata = cast(dict[str, object], raw)
    if metadata.get('origin') != IMPORTED_CONTEXT_ORIGIN:
        return None
    return _SavedContext(content=first.content, metadata=metadata, files=files)


_KEPT_AS_SAVED = frozenset({'compaction_retained:user', 'compaction_retained:user_continued', 'compaction_summary'})
"""The kinds of Codex's `imported_context` that stay as saved: prompts the user typed, and a summary read as one."""


def with_imported_parts(messages: Sequence[ModelMessage]) -> list[ModelMessage]:
    """`messages` with the Claude Code and Codex context an older import saved as `imported_context` as `imported_parts`.

    A session imported and continued in Pax before those parts was saved with what the other harness added as
    prompts, which the model would read as the user's. Converted as it is loaded, so the saved session is left
    as it was until Pax next saves it. Pax's own `imported_context` stays as it is.
    """
    return [
        replace(message, parts=[_imported_part(part) for part in message.parts])
        if isinstance(message, ModelRequest)
        else message
        for message in messages
    ]


def _imported_part(part: ModelRequestPart) -> ModelRequestPart:
    if not isinstance(part, UserPromptPart) or (saved := _saved_context(part)) is None:
        return part
    content, files, at = saved.content, saved.files, part.timestamp
    kind = text(saved.metadata.get('kind'))
    match saved.metadata.get('source'):
        # The `SOURCE`s of `claude_code_sessions` and `codex_sessions`, which import this module.
        case 'claude-code':
            if kind == 'meta' or files:
                # Only `meta` had files; any other with files keeps them as a notice.
                return claude_code_meta(content, files, at=at)
            if kind.startswith('queued_command:'):
                return claude_code_queued(content, type=kind, from_peer=False, at=at)
            if kind in ('import_start', 'import_end'):
                # Pax's notes on the change of harness, which are data like the rest when converted.
                return ClaudeCodeNoticePart(content=content, source=CLAUDE_CODE, type=kind, timestamp=at)
            return claude_code_attachment(kind, content, at=at)
        case 'codex' if kind not in _KEPT_AS_SAVED:
            role = 'developer' if kind in ('developer', 'compaction_retained:developer') else 'user'
            return codex_part(content, files, kind=kind, role=role, at=at)
        case _:
            return part


@dataclass(kw_only=True)
class _Request:
    parts: list[ModelRequestPart]
    timestamp: datetime


@dataclass(kw_only=True)
class _Response:
    parts: list[ModelResponsePart]
    timestamp: datetime
    model_name: str | None
    provider_name: str
    response_id: str | None = None
    usage: RequestUsage = field(default_factory=RequestUsage)


class HistoryBuilder:
    """Parts in transcript order, grouped into alternating requests and responses."""

    def __init__(self) -> None:
        self._turns: list[_Request | _Response] = []
        self._calls: dict[str, str] = {}

    def prompt(self, content: str | Sequence[UserContent], *, at: datetime) -> None:
        """A user message, skipped when it is empty."""
        if content:
            self.request(UserPromptPart(content, timestamp=at), at=at)

    def result(
        self,
        call_id: str,
        content: ToolReturnContent,
        *,
        at: datetime,
        outcome: Literal['success', 'failed'] = 'success',
    ) -> None:
        """A tool result, skipped when no earlier call made it, such as one compacted away."""
        if (name := self._calls.get(call_id)) is not None:
            part = ToolReturnPart(tool_name=name, content=content, tool_call_id=call_id, timestamp=at, outcome=outcome)
            self.request(part, at=at)

    def respond(
        self,
        part: ModelResponsePart,
        *,
        at: datetime,
        model_name: str | None,
        provider_name: str,
        response_id: str | None = None,
    ) -> None:
        """A part of the model's reply, joining the reply in progress unless `response_id` says it is another one."""
        last = self._turns[-1] if self._turns else None
        if not isinstance(last, _Response) or (response_id is not None and last.response_id not in (None, response_id)):
            last = _Response(
                parts=[], timestamp=at, model_name=model_name, provider_name=provider_name, response_id=response_id
            )
            self._turns.append(last)
        last.response_id = last.response_id or response_id
        last.parts.append(part)
        if isinstance(part, ToolCallPart):
            self._calls[part.tool_call_id] = part.tool_name

    def usage(self, usage: RequestUsage) -> None:
        """The token usage of the latest reply's model request."""
        response = next((turn for turn in reversed(self._turns) if isinstance(turn, _Response)), None)
        if response is not None:
            response.usage = usage

    def rollback(self, turns: int, *, starts: Callable[[ModelRequestPart], bool], ahead: Callable[[str], bool]) -> None:
        """Drop the last `turns` turns, each begun by a part that `starts` one.

        The context the harness added `ahead` of a turn, by its `kind`, goes with it, except ahead of the
        first turn: that is the session's own, which rolling back every turn keeps.
        """
        found = [
            (index, turn, position)
            for index, turn in enumerate(self._turns)
            if isinstance(turn, _Request)
            for position, part in enumerate(turn.parts)
            if starts(part)
        ]
        if turns <= 0 or not found:
            return
        index, request, position = found[-min(turns, len(found))]
        while turns < len(found) and position and ahead(imported_kind(request.parts[position - 1]) or ''):
            position -= 1
        # Results of calls from before the turn stay: they answer the reply the turn followed.
        del self._turns[index + 1 :]
        del request.parts[position:]
        if not request.parts:
            self._turns.pop()

    def reset(self) -> None:
        """Forget everything so far, as compaction replaces the history the model sees."""
        self._turns.clear()
        self._calls.clear()

    def build(self) -> list[ModelMessage]:
        """Messages any model accepts: every tool call answered, results ahead of user text."""
        messages: list[ModelMessage] = [
            ModelRequest(parts=turn.parts, timestamp=turn.timestamp)
            if isinstance(turn, _Request)
            else ModelResponse(
                parts=turn.parts,
                timestamp=turn.timestamp,
                model_name=turn.model_name,
                # The bare name the other agent sent its requests with: Pax selects models as `PROVIDER:NAME`,
                # so `label_cross_model_history` labels these turns on whichever model the conversation continues.
                # Provenance only: never resolve or route on it.
                model_id=turn.model_name,
                provider_name=turn.provider_name,
                provider_response_id=turn.response_id,
                usage=turn.usage,
            )
            for turn in self._turns
        ]
        return repair_messages(messages)

    def request(self, part: ModelRequestPart, *, at: datetime) -> None:
        """A part of the next request, joining the request in progress."""
        last = self._turns[-1] if self._turns else None
        if not isinstance(last, _Request):
            last = _Request(parts=[], timestamp=at)
            self._turns.append(last)
        last.parts.append(part)
