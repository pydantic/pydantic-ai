"""The `search_conversation_history` toolset: dependency-free BM25 ranking, or a source's own search.

The rendering core is ported from VStorm's `pydantic-deepagents`
(`pydantic_deep/features/history_archive/toolset.py`); ranking is `_history_bm25`, with BM25
parameters taken from the owning capability. The corpus comes from a `HistorySource` (one document per
persisted message, across the runs selected by the configured scope); ranking is global
within that scope, while context windows around a match stay within the match's run. A
`SearchableHistorySource` does the matching, ranking and windowing itself.
"""

from __future__ import annotations

import inspect
import json
import math
import warnings
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import TYPE_CHECKING, Any, Literal, assert_never, get_args

import anyio
from pydantic_core import ErrorDetails

from pydantic_ai import RunContext
from pydantic_ai._history_data import render_relabeled_history_as_data
from pydantic_ai._state_parts import drop_rewritten_state, may_hold_state
from pydantic_ai._utils import abandon_threads_on_cancel, is_async_callable, run_in_executor
from pydantic_ai.exceptions import UserError
from pydantic_ai.framing import neutralize_tags, register_tag
from pydantic_ai.messages import (
    CapabilityLoadDeltaPart,
    CapabilityPart,
    CompactionPart,
    InstructionBaselinePart,
    InstructionDeltaPart,
    ModelMessage,
    ModelRequest,
    ModelRequestPart,
    ModelResponsePart,
    ModelSettingsDeltaPart,
    RetryFeedbackPart,
    RetryPromptPart,  # pyright: ignore[reportDeprecated]  # TODO(v3): remove RetryPromptPart
    SpeechPart,
    StatePart,
    SystemPromptPart,
    TextPart,
    ToolAvailabilityDeltaPart,
    ToolCallPart,
    ToolReturnPart,
    UnknownCapabilityPart,
    UserPromptPart,
    error_details_ta,
)
from pydantic_ai.tools import AgentDepsT
from pydantic_ai.toolsets import FunctionToolset
from pydantic_ai_harness._history_bm25 import Bm25Params, bm25_rank, check_query, clip_window, tokenize
from pydantic_ai_harness._message_text import capability_part_text, tool_return_text, user_prompt_texts
from pydantic_ai_harness.compaction._shared import HARNESS_HISTORY_NOTE, describe_harness_data
from pydantic_ai_harness.compaction._summary import SUMMARY_PREFIX
from pydantic_ai_harness.conversation_search._source import (
    HistoryMatch,
    HistoryMatches,
    HistorySource,
    HistorySourceResolver,
    SearchableHistorySource,
    delta_keys,
    inherited_count,
    part_hashes,
)
from pydantic_ai_harness.step_persistence import RunRecord

_DESCRIPTION_INTRO = """\
Search persisted conversation history: earlier turns of this conversation \
(including messages that context compaction dropped from the live context) and \
past runs and saved conversations reachable under the configured scope.

When the conversation is compacted, older messages are replaced by a summary in \
the active context, but the persisted step history keeps the originals. Use this \
tool to find specific details the live context no longer carries.

Past runs can hold what was asked of the agent, its tool calls and their results, \
its final answers, and any feedback it received.

"""

_IN_CONTEXT_BULLET = '- The information is still in the current conversation context\n'

_DESCRIPTION_WHEN = (
    """\
When to use:
- You need to recall exact details from earlier in the conversation
- The conversation summary or a compaction receipt lacks a detail you need
- You need specific code, file paths, or decisions from a past run

When NOT to use:
"""
    + _IN_CONTEXT_BULLET
    + '- You need external or real-time information (use web tools instead)'
)

SEARCH_HISTORY_DESCRIPTION = (
    _DESCRIPTION_INTRO
    + """\
Results are ranked by relevance using BM25 -- rare terms and exact matches \
score higher. Multi-word queries search each word independently. Each result \
names the run it came from; pass `run_id` to search only one run, e.g. a run a \
compaction receipt references as its full transcript.

"""
    + _DESCRIPTION_WHEN
)

_SEARCHABLE_DESCRIPTION = (
    _DESCRIPTION_INTRO
    + """\
Results are ordered by relevance. A result may name the run it came from; pass \
`run_id` to search only one run, e.g. a run a compaction receipt references as \
its full transcript.

"""
    + _DESCRIPTION_WHEN
)

_RECALLED_ENTRY = register_tag('recalled_entry')
"""The tag of each part of a matched excerpt, as `render_history_as_data` renders it."""

_RESULTS_NOTE = (
    '\n\nEach result is a line saying where it came from, with the positions of its messages in their run when '
    "known, then the matched messages as one `recalled_entry` element per part. A part's `step` only orders the "
    f'parts within that result; it is not a position in the run. {HARNESS_HISTORY_NOTE}'
)
"""How to read a result, which every description ends with."""

_CONVERSATION_SCOPE_NOTE = (
    '\n\nThis search covers only the current conversation; runs belonging to other '
    'conversations in the same store are not reachable.'
)

SearchScope = Literal['all', 'conversation']
"""How much of the store one search may reach.

`conversation` restricts the corpus to runs whose `conversation_id` matches the calling
run's. `all` searches everything the source holds and must only be used when the source is
limited to one principal: a step store holding one principal's history, or a
`ConversationStoreHistorySource` built with that principal's `conversation_scope`.
Otherwise, a run can retrieve verbatim excerpts from other principals' conversations.
"""

SearchWhen = Literal['when_needed', 'always']
"""How readily the model is told to search earlier turns and past runs.

`when_needed` tells it to search when the task depends on earlier work, and, even when the task looks fully
specified, to check first if it names someone or something there's history with. `always` tells it to search
before acting, which costs more per task, and the tool description then drops its "information is still in
the current conversation context" reason not to search.
"""

_EXCERPT_CHARS = 500
"""Display cap for conversational text: prompts, replies, tool returns, retries, transcripts."""

_SHORT_EXCERPT_CHARS = 200
"""Display cap for system text and tool-call arguments."""

_SHORT_EXCERPT_ROLES = ('system', 'tool_call')
"""The roles of the elements cut to `_SHORT_EXCERPT_CHARS`."""

_ECHOED_QUERY_CHARS = 200
"""How much of the query the result header repeats back."""

SEARCH_DEADLINE_SECONDS = 60.0
"""How long one search may run before it stops and the tool result says so.

Over a `HistorySource`, a search loads every in-scope run's snapshots before it scores the newest
`max_scanned_messages`, so a long conversation in a large store can take minutes. The deadline is
checked at each await, so a store read already in progress finishes first.
"""

DEFAULT_MAX_SCANNED_MESSAGES = 2_000
"""How many of the newest indexed messages one search scores by default.

Scoring runs synchronously on the event loop, so this bounds how long one search holds it:
a 32-term query over 2,000 short messages takes tens of milliseconds.
"""


def check_scope(scope: SearchScope) -> None:
    """Reject an unknown `scope`: only `conversation` filters, so any other value would search every run."""
    if scope not in get_args(SearchScope):
        raise ValueError(f"`scope` must be 'all' or 'conversation', got {scope!r}.")


def check_search_when(search_when: SearchWhen) -> None:
    """Reject an unknown `search_when`: any other value would silently get the `when_needed` text."""
    if search_when not in get_args(SearchWhen):
        raise ValueError(f"`search_when` must be 'when_needed' or 'always', got {search_when!r}.")


def _echo_query(query: str) -> str:
    """The query as the result header repeats it, cut to `_ECHOED_QUERY_CHARS`."""
    return query if len(query) <= _ECHOED_QUERY_CHARS else query[:_ECHOED_QUERY_CHARS] + '...'


def _retry_text(content: list[ErrorDetails] | str) -> str:
    """Retry feedback as text: the plain message, or its validation errors as compact JSON.

    Serialized with core's `error_details_ta`, without `ctx`, like the errors of a retried
    `ToolReturnPart` (which core also strips of an `input` repeated across root-level errors).
    `RetryFeedbackPart.model_response()` would also add the fence and the line that says the
    application is speaking, which do not help a search.
    """
    if isinstance(content, str):
        return content
    return error_details_ta.dump_json(content, exclude={'__all__': {'ctx'}}).decode()


def _format_request_part(part: ModelRequestPart) -> str | None:
    """Render one request part to a line of index text, or `None` for non-content parts."""
    match part:
        case UserPromptPart():
            return f'User: {" ".join(user_prompt_texts(part))}'
        case SystemPromptPart():
            return _format_system_prompt(part)
        case InstructionDeltaPart():
            return f'System: {part.render()}'
        case ToolReturnPart():
            if part.outcome == 'retried':
                # A retried call reads as a retry rather than a return: why a run changed course is what
                # makes it worth recalling. `model_response_str` renders a validation failure's serialized
                # errors the way the model was shown them, unwrapped because the `{"error": ...}` envelope
                # is a wire detail; `str(part.content)` would put a Python repr in the index.
                retry = part.model_response_str(wrap_if_error=False)
                return f'Retry [{part.tool_name}]: {retry}'
            # `tool_return_text` names each file instead of spelling out its bytes.
            return f'Tool [{part.tool_name}]: {tool_return_text(part)}'
        case RetryFeedbackPart():
            # The same feedback for a response that answered no particular call. No tool name: it is
            # never bound to a call.
            return f'Retry: {_retry_text(part.content)}'
        # TODO(v3): remove RetryPromptPart
        case RetryPromptPart():  # pyright: ignore[reportDeprecated]
            # The part the two above replaced. A stored history loads as one of them, but code that
            # builds one by hand and passes it as `message_history` still puts an instance here, and
            # this reads the history before the model translates it.
            return f'Retry [{part.tool_name}]: {_retry_text(part.content)}'
        case CompactionPart():
            # An application's own summary is conversation content; `SummarizingCompaction`'s are dropped upstream.
            return f'Summary: {part.content}' if part.content else None
        case SpeechPart():
            # A realtime user turn: index the spoken transcript so speech is searchable, not the
            # raw audio. `transcript` is optional, so an audio-only part contributes no text.
            if not part.transcript:
                return None
            return f'Speech [{part.speaker}]: {part.transcript}'
        case CapabilityPart():
            return _format_capability_part(part)
        # Tool-list, capability, instruction and effort bookkeeping rather than conversation. Listed explicitly so the
        # fallback below stays a real runtime branch.
        case (
            ToolAvailabilityDeltaPart()
            | CapabilityLoadDeltaPart()
            | InstructionBaselinePart()
            | ModelSettingsDeltaPart()
        ):
            return None
        # Reachable only on a pydantic-ai release newer than this one: a part type newer than this code contributes
        # nothing. `assert_never` under `TYPE_CHECKING` keeps the match exhaustive for pyright without crashing at
        # runtime on a newer pydantic-ai.
        case _:  # pragma: no cover
            if TYPE_CHECKING:
                assert_never(part)
            return None


def _format_system_prompt(part: SystemPromptPart) -> str | None:
    """A system prompt's line of index text, or `None` for a request-scoped one.

    A request-scoped prompt applied to its own request only, so it isn't conversation, and the excerpt leaves it out:
    indexing it would rank a message on text its excerpt never shows.
    """
    # Defensive for sources that do not filter compaction artifacts;
    # `SnapshotHistorySource` already excludes them from the corpus.
    if part.content.startswith(SUMMARY_PREFIX):
        return '[Compaction summary]'
    if part.scope == 'request':
        return None
    return f'System: {part.content}'


def _format_capability_part(part: CapabilityPart) -> str | None:
    """What a capability told the model, such as a sub-agent's report or a background tool's result, or `None`.

    Labeled with its kind, never as the user's, the way `SummarizingCompaction` shows it. A request-scoped part applied
    to its own request only, so it isn't conversation.
    """
    if part.scope == 'request':
        return None
    return f'[{part.kind}]: {capability_part_text(part)}'


def format_message(message: ModelMessage) -> str:
    """Render one message to the text the BM25 index and `SqliteIndexedHistorySource` search.

    Never shown to a model: a match is shown with `_render_excerpt`. Content is kept full-length, so terms past the
    excerpt's cut stay findable.

    A message's text is its parts' lines joined, with nothing rendered for the message as a whole:
    `SqliteIndexedHistorySource` caches words part by part and relies on it.
    """
    lines: list[str] = []

    if isinstance(message, ModelRequest):
        for part in message.parts:
            line = _format_request_part(part)
            if line is not None:
                lines.append(line)
    else:
        for part in message.parts:
            if isinstance(part, TextPart):
                lines.append(f'Assistant: {part.content}')
            elif isinstance(part, ToolCallPart):
                args = json.dumps(part.args_as_dict(), ensure_ascii=False)
                lines.append(f'Tool Call [{part.tool_name}]: {args}')
            elif isinstance(part, SpeechPart) and part.transcript:
                # `SpeechPart` is in the response union too: a realtime assistant turn. Index the
                # transcript so spoken replies are searchable. Any other response part (thinking,
                # file, native-tool bookkeeping) is deliberately skipped rather than misrendered,
                # so a new upstream part degrades to "not indexed" instead of crashing the run.
                lines.append(f'Speech [{part.speaker}]: {part.transcript}')

    return '\n'.join(lines)


DEFAULT_BM25_K1 = 1.5
"""Mirrors `ConversationSearch.bm25_k1`, which stays a literal so the public API check reads an unchanged default."""
DEFAULT_BM25_B = 0.75
"""Mirrors `ConversationSearch.bm25_b`. If either pair diverges, a default searchable source is rejected."""


def normalize_utc(dt: datetime) -> datetime:
    """Return `dt` as a timezone-aware UTC datetime, treating naive values as UTC."""
    return dt.replace(tzinfo=UTC) if dt.tzinfo is None else dt.astimezone(UTC)


def parse_since(since: str) -> datetime | None:
    """Parse an ISO 8601 date (`YYYY-MM-DD`) or timestamp into a UTC `datetime`, or `None` if invalid."""
    raw = since.strip()
    if not raw:
        return None
    try:
        return normalize_utc(datetime.fromisoformat(raw))
    except (ValueError, OverflowError):
        return None


def message_timestamp(message: ModelMessage, fallback: datetime | None = None) -> datetime | None:
    """The UTC timestamp of `message`, falling back to its first timestamped part or `fallback`."""
    raw: datetime | None = message.timestamp
    if raw is None:
        for part in message.parts:
            part_ts = getattr(part, 'timestamp', None)
            if isinstance(part_ts, datetime):
                raw = part_ts
                break
    if raw is None:
        raw = fallback
    if raw is None:
        return None
    try:
        return normalize_utc(raw)
    except OverflowError:
        return None


def filter_messages_since(
    messages: list[ModelMessage], first_index: int, since: datetime, *, fallback: datetime | None = None
) -> list[tuple[list[ModelMessage], int]]:
    """Keep contiguous slices of `messages` at or after `since`, preserving their starting index."""
    slices: list[tuple[list[ModelMessage], int]] = []
    current: list[ModelMessage] = []
    start = first_index
    for offset, message in enumerate(messages):
        ts = message_timestamp(message, fallback=fallback)
        if ts is not None and ts >= since:
            if not current:
                start = first_index + offset
            current.append(message)
        elif current:
            slices.append((current, start))
            current = []
    if current:
        slices.append((current, start))
    return slices


def _clipped_window(
    section_index: int, line_index: int, length: int, context_lines: int, shown: set[tuple[int, int]]
) -> range:
    start = max(0, line_index - context_lines)
    stop = min(length, line_index + context_lines + 1)
    while start < line_index and (section_index, start) in shown:
        start += 1
    while stop - 1 > line_index and (section_index, stop - 1) in shown:
        stop -= 1
    return range(start, stop)


def _recency_candidates(sections: list[Section]) -> list[tuple[datetime, int, int]]:
    epoch = datetime.min.replace(tzinfo=UTC)
    candidates: list[tuple[datetime, int, int]] = []
    for section_index, section in enumerate(sections):
        assert section.timestamps is not None
        for line_index, ts in enumerate(section.timestamps):
            candidates.append((ts or epoch, section_index, line_index))
    candidates.sort(reverse=True)
    return candidates


def recent_windows(sections: list[Section], *, limit: int, context_lines: int) -> list[tuple[Section, range, int]]:
    """Up to `limit` newest non-overlapping windows across `sections`, ordered by message timestamp descending."""
    windows: list[tuple[Section, range, int]] = []
    shown: set[tuple[int, int]] = set()
    for _, section_index, line_index in _recency_candidates(sections):
        if len(windows) == limit:
            break
        if (section_index, line_index) in shown:
            continue
        section = sections[section_index]
        window = _clipped_window(section_index, line_index, len(section.messages), context_lines, shown)
        shown.update((section_index, index) for index in window)
        windows.append((section, window, line_index))
    return windows


def _is_source(value: object) -> bool:
    return isinstance(value, (HistorySource, SearchableHistorySource))


def _accepts_since(search_fn: Any) -> bool:
    """Whether a `SearchableHistorySource.search` method explicitly declares a `since` parameter."""
    try:
        params = inspect.signature(search_fn).parameters
    except (TypeError, ValueError):  # pragma: no cover
        return False
    since_param = params.get('since')
    return since_param is not None and since_param.kind in (
        inspect.Parameter.POSITIONAL_OR_KEYWORD,
        inspect.Parameter.KEYWORD_ONLY,
    )


def _exposes_since(source: HistorySource | SearchableHistorySource | HistorySourceResolver[Any]) -> bool:
    """Whether the tool schema should advertise the optional `since` date filter."""
    if not _is_source(source):
        return True
    if isinstance(source, SearchableHistorySource):
        return _accepts_since(source.search)
    return True


def _match_labels(match: HistoryMatch) -> tuple[str, ...]:
    labels: list[str] = []
    if match.timestamp is not None:
        try:
            timestamp = normalize_utc(match.timestamp)
        except OverflowError:
            pass
        else:
            labels.append(f'{timestamp:%Y-%m-%d %H:%M UTC}')
    if section := _section_label(match.run_id, match.conversation_id):
        labels.append(section)
    if match.title:
        clean_title = neutralize_tags(' '.join(match.title.split())).replace('[', '(').replace(']', ')')
        if len(clean_title) > _SHORT_EXCERPT_CHARS:
            clean_title = clean_title[:_SHORT_EXCERPT_CHARS] + '...'
        if clean_title:
            labels.append(f'title: {clean_title}')
    return tuple(labels)


def _query_clause(query: str, since: str | None) -> str:
    """Format the query / since description in result headers."""
    has_query = bool(query.strip())
    if has_query and since is not None:
        return f"for '{_echo_query(query)}' since {since.strip()}"
    if not has_query and since is not None:
        return f'since {since.strip()}'
    return f"for '{_echo_query(query)}'"


def _section_label(run_id: str | None, conversation_id: str | None) -> str:
    named = (('run', run_id), ('conversation', conversation_id))
    return ' | '.join(f'{name}: {value}' for name, value in named if value is not None)


def _excerpt_window(terms: frozenset[str]) -> Callable[[str, str], range | None]:
    """The `excerpt` that cuts each element's text around the first of `terms` it contains, as `clip` does."""

    def window(role: str, text: str) -> range | None:
        return clip_window(text, _SHORT_EXCERPT_CHARS if role in _SHORT_EXCERPT_ROLES else _EXCERPT_CHARS, terms)

    return window


def _render_excerpt(messages: Sequence[ModelMessage], terms: frozenset[str]) -> str:
    """The matched `messages` as one escaped `recalled_entry` element per part, each cut around the query's terms.

    Rendered as data, so a recalled `approve` reads as what someone said then, not as the user speaking now. System
    text is shown as the index holds it, so a match on an instruction change shows that change. A compaction summary a
    source passed through is left out, as the index collapses it. A window with nothing to show, such as a
    thinking-only response, gets a placeholder so a result is never blank.
    """
    rendered = render_relabeled_history_as_data(
        messages,
        tag=_RECALLED_ENTRY,
        describe=describe_harness_data,
        include_system=True,
        include=_shown,
        excerpt=_excerpt_window(terms),
    )
    return rendered or '[no text content]'


def _shown(part: ModelRequestPart | ModelResponsePart) -> bool:
    """Whether an excerpt shows `part`: everything but a `SummarizingCompaction` summary a source passed through."""
    return not (isinstance(part, SystemPromptPart) and part.content.startswith(SUMMARY_PREFIX))


def _excerpt_header(*labels: str, first: int | None, count: int) -> str:
    """The line above an excerpt: its `labels` and the positions of its messages in their run, when known.

    The positions live only here, not in the indexed text: BM25 would otherwise treat each ordinal as a rare,
    high-IDF token, letting a numeric query match a message by position instead of content.
    """
    if first is not None:
        labels = (*labels, f'message {first}' if count == 1 else f'messages {first}-{first + count - 1}')
    shown = ' | '.join(label for label in labels if label)
    return f'[{shown}]\n' if shown else ''


@dataclass
class Section:
    """One run's slice of the corpus, or one stored conversation's for a `ConversationStoreHistorySource`.

    `messages` and `index_lines` are index-aligned. `first_index` is the position of
    `messages[0]` in the run's full record, so excerpt numbering matches a `run_id` search
    even when history inherited from earlier runs was left out of this section.
    """

    label: str
    messages: list[ModelMessage]
    index_lines: list[str]
    first_index: int
    timestamps: list[datetime | None] | None = None


def newest_sections(loaded: list[tuple[str, list[ModelMessage], int]], limit: int) -> tuple[list[Section], int]:
    """Sections holding the newest `limit` of the `(label, messages, first_index)` runs, and the total message count.

    Runs arrive oldest first, so this walks them backwards and cuts the oldest run that crosses
    `limit`, keeping its numbering. Only kept messages are rendered for the index.
    """
    total = sum(len(messages) for _, messages, _ in loaded)
    sections: list[Section] = []
    for label, messages, first_index in reversed(loaded):
        if limit == 0:
            break
        skipped = max(0, len(messages) - limit)
        kept = messages[skipped:]
        limit -= len(kept)
        sections.append(
            Section(
                label=label,
                messages=kept,
                index_lines=[format_message(message) for message in kept],
                first_index=first_index + skipped,
            )
        )
    sections.reverse()
    return sections, total


def _make_dated_section(
    label: str, messages: list[ModelMessage], first_index: int, timestamps: list[datetime | None]
) -> Section:
    return Section(
        label=label,
        messages=messages,
        index_lines=[format_message(message) for message in messages],
        first_index=first_index,
        timestamps=timestamps,
    )


def _contiguous_sections(
    label: str,
    messages: list[ModelMessage],
    first_index: int,
    timestamps: list[datetime | None],
    kept_offsets: set[int],
) -> list[Section]:
    sections: list[Section] = []
    run_msgs: list[ModelMessage] = []
    run_ts: list[datetime | None] = []
    start = first_index
    for offset, (message, ts) in enumerate(zip(messages, timestamps, strict=True)):
        if offset in kept_offsets:
            if not run_msgs:
                start = first_index + offset
            run_msgs.append(message)
            run_ts.append(ts)
        elif run_msgs:
            sections.append(_make_dated_section(label, run_msgs, start, run_ts))
            run_msgs, run_ts = [], []
    if run_msgs:
        sections.append(_make_dated_section(label, run_msgs, start, run_ts))
    return sections


def newest_dated_sections(
    loaded: list[tuple[str, list[ModelMessage], int]],
    limit: int,
    *,
    fallbacks: Sequence[datetime | None] | None = None,
) -> tuple[list[Section], int]:
    """Sections holding the `limit` newest messages by timestamp across `loaded`, preserving contiguous slices."""
    epoch = datetime.min.replace(tzinfo=UTC)
    per_entry_ts: list[list[datetime | None]] = [
        [
            message_timestamp(message, fallback=fallbacks[entry_idx] if fallbacks is not None else None)
            for message in messages
        ]
        for entry_idx, (_, messages, _) in enumerate(loaded)
    ]
    ranked = [
        (per_entry_ts[entry_idx][offset] or epoch, entry_idx, offset)
        for entry_idx, (_, messages, _) in enumerate(loaded)
        for offset in range(len(messages))
    ]
    total = len(ranked)
    if total <= limit:
        sections = [
            _make_dated_section(label, messages, first_index, per_entry_ts[entry_idx])
            for entry_idx, (label, messages, first_index) in enumerate(loaded)
        ]
        return sections, total
    ranked.sort(reverse=True)
    kept_by_entry: dict[int, set[int]] = {}
    for _, entry_idx, offset in ranked[:limit]:
        kept_by_entry.setdefault(entry_idx, set()).add(offset)
    sections: list[Section] = []
    for entry_idx, (label, messages, first_index) in enumerate(loaded):
        if (kept_offsets := kept_by_entry.get(entry_idx)) is not None:
            sections.extend(_contiguous_sections(label, messages, first_index, per_entry_ts[entry_idx], kept_offsets))
    return sections, total


def rank_windows(
    query: str, sections: list[Section], params: Bm25Params, *, limit: int, context_lines: int
) -> tuple[bool, list[tuple[Section, range, int, float]]]:
    """The best `limit` matches over `sections`, as `(section, window, match, score)`, indices into the section.

    Ranking is BM25 over every message of `sections`. A window stays within its section, and a message already
    shown by a better match is not matched again. The first value says whether any message matched, which can be
    true with no windows when `limit` is zero.
    """
    # Documents are index-aligned across the flattened sections.
    flat_index_lines: list[str] = []
    locations: list[tuple[int, int]] = []
    for section_index, section in enumerate(sections):
        for line_index, line in enumerate(section.index_lines):
            flat_index_lines.append(line)
            locations.append((section_index, line_index))

    windows: list[tuple[Section, range, int, float]] = []
    shown: set[tuple[int, int]] = set()
    ranked = bm25_rank(query, flat_index_lines, params)
    for doc_index, score in ranked:
        if len(windows) == limit:
            break
        section_index, line_index = locations[doc_index]
        if (section_index, line_index) in shown:
            continue
        section = sections[section_index]
        window = range(max(0, line_index - context_lines), min(len(section.messages), line_index + context_lines + 1))
        # Record the whole emitted window so a neighbouring match whose context
        # overlaps this one is skipped instead of repeating the same lines.
        shown.update((section_index, index) for index in window)
        windows.append((section, window, line_index, score))
    return bool(ranked), windows


def _searched_note(searched: int, total: int | None) -> str:
    """Say the corpus was cut, so the model never reads "no matches" as "never said"."""
    if total is None:
        return f'the newest {searched} persisted messages the search reached; older messages were not searched'
    return f'the newest {searched} of {total} persisted messages; older messages were not searched'


def _reject_scan_options(*, max_scanned_messages: int, bm25_k1: float, bm25_b: float) -> None:
    """Raise if an option that only configures the scan was set for a `SearchableHistorySource`."""
    scan_options = (
        ('max_scanned_messages', max_scanned_messages, DEFAULT_MAX_SCANNED_MESSAGES),
        ('bm25_k1', bm25_k1, DEFAULT_BM25_K1),
        ('bm25_b', bm25_b, DEFAULT_BM25_B),
    )
    ignored = ', '.join(f'`{name}`' for name, value, default in scan_options if value != default)
    if ignored:
        raise UserError(f'{ignored} cannot be set with a `SearchableHistorySource`, which ranks its own matches.')


class _ConversationStatements:
    """Each statement of a conversation once, in order, as the `history` `drop_rewritten_state` decides against.

    A run's record repeats the statements it inherited, with their `record_id`: a repeated copy would read as a later
    statement that replaced the earlier one. Only the statements are kept, so deciding for each run or match doesn't
    rescan the conversation, and the records they came from needn't be kept.
    """

    def __init__(self) -> None:
        self._seen: set[str] = set()
        self._parts: list[ModelRequestPart] = []

    def add(self, messages: Iterable[ModelMessage]) -> None:
        """Take the statements of `messages`, the next messages of the conversation, that weren't taken before."""
        for message in messages:
            if not isinstance(message, ModelRequest):
                continue
            for part in message.parts:
                if isinstance(part, StatePart | UnknownCapabilityPart) and part.record_id not in self._seen:
                    self._seen.add(part.record_id)
                    self._parts.append(part)

    def history(self) -> list[ModelMessage]:
        """The statements taken so far, as one request."""
        return [ModelRequest(parts=list(self._parts))]


def _drop_rewritten_state_each(
    groups: Sequence[Sequence[ModelMessage]], history: list[ModelMessage]
) -> list[list[ModelMessage]]:
    """Each of `groups` without the statements `history` replaced, deciding which those are once for all."""
    dropped = drop_rewritten_state([message for group in groups for message in group], history=history)
    each: list[list[ModelMessage]] = []
    start = 0
    for group in groups:
        each.append(dropped[start : start + len(group)])
        start += len(group)
    return each


async def _searched_statements(
    source: HistorySource, runs: Sequence[RunRecord], histories: dict[str, list[ModelMessage]]
) -> dict[str | None, _ConversationStatements]:
    """The statements of each conversation a run in `histories` is in, reading its other runs from `source`."""
    searched = {run.conversation_id for run in runs if run.run_id in histories}
    statements: dict[str | None, _ConversationStatements] = {}
    for run in runs:
        if run.conversation_id not in searched:
            continue
        messages = histories.get(run.run_id)
        if messages is None:
            messages = await source.run_history(run_id=run.run_id)
        statements.setdefault(run.conversation_id, _ConversationStatements()).add(messages)
    return statements


async def without_rewritten_state(
    source: HistorySource, runs: Sequence[RunRecord], histories: dict[str, list[ModelMessage]]
) -> dict[str, list[ModelMessage]]:
    """`histories` without the statements of `on_change='rewrite'` keys that a later statement replaced.

    The agent's requests leave those values off (`StatePart.on_change`), so a search must not put them back in front of
    the model. Which ones are replaced is decided against each conversation's whole history, from every run in `runs`
    that shares it, since the statement that replaces a value is usually in a later run than the one searched. Runs with
    no conversation id, which only a store written outside `Agent.run` holds, count as one conversation: a run can
    continue another without saying so, and leaving out a value a run that didn't continue it replaced loses recall,
    where keeping one a continuing run replaced would leak it. The other runs are only loaded when a searched one may
    hold a statement, and only their statements are kept. Each statement counts once, where it first appears, so
    `histories` may hold each run's whole record or only the messages it added.
    """
    if not any(may_hold_state(messages) for messages in histories.values()):
        return histories

    kept: dict[str, list[ModelMessage]] = {}
    for conversation, taken in (await _searched_statements(source, runs, histories)).items():
        members = [run.run_id for run in runs if run.conversation_id == conversation and run.run_id in histories]
        each = _drop_rewritten_state_each([histories[run_id] for run_id in members], taken.history())
        kept.update(zip(members, each))
    return {run.run_id: kept[run.run_id] for run in runs if run.run_id in histories}


def _validate_toolset_options(
    *, max_matches: int, context_lines: int, bm25_k1: float, bm25_b: float, max_scanned_messages: int
) -> None:
    if max_matches < 0:
        raise ValueError(f'max_matches must be non-negative, got {max_matches!r}.')
    if context_lines < 0:
        raise ValueError(f'context_lines must be non-negative, got {context_lines!r}.')
    # A negative k1 can zero `bm25_score`'s denominator (k1=-1, b=0, tf=1); `nan`
    # and `inf` slip past an ordering check (`nan < 0` is false) and turn every
    # score into `nan`, which the `score > 0` filter then drops as a non-match.
    # The `bm25_b` range check already excludes both.
    if not math.isfinite(bm25_k1) or bm25_k1 < 0:
        raise ValueError(f'bm25_k1 must be a non-negative finite number, got {bm25_k1!r}.')
    if not 0.0 <= bm25_b <= 1.0:
        raise ValueError(f'bm25_b must be between 0.0 and 1.0, got {bm25_b!r}.')
    if max_scanned_messages < 1:
        raise ValueError(f'max_scanned_messages must be positive, got {max_scanned_messages!r}.')


def _build_tool_description(*, use_searchable_desc: bool, search_when: SearchWhen, scope: SearchScope) -> str:
    description = _SEARCHABLE_DESCRIPTION if use_searchable_desc else SEARCH_HISTORY_DESCRIPTION
    if search_when == 'always':
        description = description.replace(_IN_CONTEXT_BULLET, '')
    if scope == 'conversation':
        description += _CONVERSATION_SCOPE_NOTE
    return description + _RESULTS_NOTE


def _empty_corpus_message(*, conversation_id: str | None, query: str, since: str | None) -> str:
    if since is not None:
        return f'No matches {_query_clause(query, since)} in persisted history.'
    if conversation_id is not None:
        # Naming the scope keeps the "pair with `StepPersistence`" advice below from
        # misdirecting a caller who already did: under conversation scope an empty
        # corpus usually means the earlier runs carry a different conversation id.
        # It reveals nothing about whether other conversations exist in the store.
        return (
            'No persisted history in this conversation yet. Search covers only runs '
            "sharing this run's conversation id, which comes from an explicit "
            '`conversation_id=` argument or is inherited from `message_history`; runs '
            'started with neither belong to other conversations.'
        )
    return (
        'No persisted conversation history to search yet. History accumulates '
        'as runs persist their steps (pair this capability with `StepPersistence` '
        'on a shared store).'
    )


def _slice_runs(
    searched: Sequence[RunRecord],
    added: dict[str, list[ModelMessage]],
    inherited: dict[str, int],
    since: datetime | None,
) -> tuple[list[tuple[str, list[ModelMessage], int]], list[datetime | None]]:
    loaded: list[tuple[str, list[ModelMessage], int]] = []
    fallbacks: list[datetime | None] = []
    for run in searched:
        messages = added[run.run_id]
        if not messages:
            continue
        label = _section_label(run.run_id, run.conversation_id)
        if since is None:
            loaded.append((label, messages, inherited[run.run_id]))
            fallbacks.append(run.started_at)
        else:
            for kept, start in filter_messages_since(messages, inherited[run.run_id], since, fallback=run.started_at):
                loaded.append((label, kept, start))
                fallbacks.append(run.started_at)
    return loaded, fallbacks


class ConversationSearchToolset(FunctionToolset[AgentDepsT]):
    """A single `search_conversation_history` tool over a history source."""

    def __init__(
        self,
        source: HistorySource | SearchableHistorySource | HistorySourceResolver[AgentDepsT],
        *,
        tool_id: str,
        max_matches: int,
        context_lines: int,
        bm25_k1: float = DEFAULT_BM25_K1,
        bm25_b: float = DEFAULT_BM25_B,
        scope: SearchScope = 'conversation',
        max_scanned_messages: int = DEFAULT_MAX_SCANNED_MESSAGES,
        search_when: SearchWhen = 'when_needed',
    ) -> None:
        super().__init__(id=tool_id)
        check_scope(scope)
        check_search_when(search_when)
        _validate_toolset_options(
            max_matches=max_matches,
            context_lines=context_lines,
            bm25_k1=bm25_k1,
            bm25_b=bm25_b,
            max_scanned_messages=max_scanned_messages,
        )
        static_source = _is_source(source)
        if not static_source and not callable(source):
            raise TypeError(
                '`source` must be a `HistorySource`, a `SearchableHistorySource`, or a callable resolver, '
                f'got {type(source).__name__}.'
            )
        searchable = static_source and isinstance(source, SearchableHistorySource)
        if searchable:
            _reject_scan_options(max_scanned_messages=max_scanned_messages, bm25_k1=bm25_k1, bm25_b=bm25_b)
        self._source: HistorySource | SearchableHistorySource | HistorySourceResolver[AgentDepsT] = source
        self._max_scanned_messages = max_scanned_messages
        # One warning per instance, so a retrying model does not repeat it on every call. A
        # `ConversationSearch` hands its own flag in here and reads it back, since it builds a
        # toolset per search.
        self._scan_limit_warned = False
        self._max_matches = max_matches
        self._context_lines = context_lines
        self._params = Bm25Params(k1=bm25_k1, b=bm25_b)
        self._scope: SearchScope = scope
        use_searchable_desc = searchable or not static_source
        description = _build_tool_description(
            use_searchable_desc=use_searchable_desc, search_when=search_when, scope=scope
        )
        exposes_since = _exposes_since(source) and _accepts_since(self.search_conversation_history)
        if use_searchable_desc:
            tool_fn = self._search_dated_source_tool if exposes_since else self._search_source_tool
        else:
            tool_fn = self.search_conversation_history
        self.add_function(
            tool_fn,
            name='search_conversation_history',
            description=description,
        )

    async def search_conversation_history(
        self,
        ctx: RunContext[AgentDepsT],
        query: str = '',
        run_id: str | None = None,
        since: str | None = None,
    ) -> str:
        """Search persisted conversation history using BM25 ranking.

        Args:
            ctx: The active run context.
            query: Text to search for. Multi-word queries search each word
                independently -- rare terms score higher than common ones.
                At most 1,000 characters and 32 unique terms. May be omitted
                when `since` is set to list the newest entries from that date on.
            run_id: Search only this run's history. Use it to resolve a run
                another tool or a compaction receipt referenced.
            since: ISO 8601 date (`YYYY-MM-DD`, UTC) or timestamp; return only
                entries from this time onward.
        """
        if query:
            check_query(query)
        return await self._search(ctx, query, run_id, since)

    async def _search_source_tool(self, ctx: RunContext[AgentDepsT], query: str, run_id: str | None = None) -> str:
        """Search persisted conversation history.

        Args:
            ctx: The active run context.
            query: Text to search for. At most 1,000 characters and 32 unique terms.
            run_id: Search only this run's history. Use it to resolve a run
                another tool or a compaction receipt referenced.
        """
        # The parameter descriptions the model sees come from this docstring, so they promise no ranking method.
        return await self.search_conversation_history(ctx, query, run_id)

    async def _search_dated_source_tool(
        self,
        ctx: RunContext[AgentDepsT],
        query: str = '',
        run_id: str | None = None,
        since: str | None = None,
    ) -> str:
        """Search persisted conversation history.

        Args:
            ctx: The active run context.
            query: Text to search for. At most 1,000 characters and 32 unique terms.
                May be omitted when `since` is set to list the newest entries from that date on.
            run_id: Search only this run's history. Use it to resolve a run
                another tool or a compaction receipt referenced.
            since: ISO 8601 date (`YYYY-MM-DD`, UTC) or timestamp; return only
                entries from this time onward.
        """
        if since is None:
            return await self.search_conversation_history(ctx, query, run_id)
        return await self.search_conversation_history(ctx, query, run_id, since=since)

    async def _resolve_source(self, ctx: RunContext[AgentDepsT]) -> HistorySource | SearchableHistorySource:
        source = self._source
        if isinstance(source, (HistorySource, SearchableHistorySource)):
            return source
        raw: object = source(ctx) if is_async_callable(source) else await run_in_executor(source, ctx)
        resolved: object = await raw if inspect.isawaitable(raw) else raw
        if not isinstance(resolved, (HistorySource, SearchableHistorySource)):
            raise UserError(
                '`source` resolver must return a `HistorySource` or `SearchableHistorySource`, '
                f'got {type(resolved).__name__}.'
            )
        if isinstance(resolved, SearchableHistorySource):
            _reject_scan_options(
                max_scanned_messages=self._max_scanned_messages,
                bm25_k1=self._params.k1,
                bm25_b=self._params.b,
            )
        return resolved

    async def _search(
        self, ctx: RunContext[AgentDepsT], query: str, run_id: str | None, since: str | None = None
    ) -> str:
        # The deadline lives here, in the method `ConversationSearch` replaces with its durable `search`
        # operation, so it runs inside that operation and the engine journals the stopped result. Around the
        # operation, on an engine that runs tools in workflow code, it would cancel the operation instead.
        resolved_searchable = isinstance(self._source, SearchableHistorySource)
        with anyio.move_on_after(SEARCH_DEADLINE_SECONDS), abandon_threads_on_cancel():
            return await self._search_within_deadline(ctx, query, run_id, since)
        # Not an error: the model gets a result it can act on, and the next turn is unaffected.
        stopped = (
            f'The search stopped after {SEARCH_DEADLINE_SECONDS:g} seconds without finishing, so this is not '
            'evidence that nothing matches.'
        )
        if resolved_searchable or not _is_source(self._source):
            # The time went to the source's own search or resolver, not to rebuilding the corpus.
            return f'{stopped} The history search did not answer in time.'
        if run_id is not None:
            return f"{stopped} This run's history is too large to search in full."
        return (
            f"{stopped} The history in scope is too large to search in full; pass `run_id` to search one run's history."
        )

    async def _search_within_deadline(
        self, ctx: RunContext[AgentDepsT], query: str, run_id: str | None, since: str | None = None
    ) -> str:
        since_dt: datetime | None = None
        if since is not None:
            since_dt = parse_since(since)
            if since_dt is None:
                return f'{since!r} is not a valid date: pass an ISO date (YYYY-MM-DD) or timestamp.'
            if not query.strip():
                query = ''
        elif not query.strip() and _exposes_since(self._source):
            return 'Give a `query`, a `since` date, or both.'

        conversation_id = self._resolve_conversation_id(ctx)
        if self._scope == 'conversation' and conversation_id is None:
            return (
                'Conversation-scoped search needs a conversation id, and this run has none. '
                'Pass `conversation_id=` to `Agent.run(...)` so the search can tell this '
                "conversation's history from other conversations in the same store."
            )

        source = await self._resolve_source(ctx)
        if isinstance(source, SearchableHistorySource):
            return await self._search_source(source, query, run_id, conversation_id, since=since, since_dt=since_dt)

        sections, total_messages = await self._load_sections(source, run_id, conversation_id, since=since_dt)
        if run_id is not None and not sections:
            if since is not None:
                return f'No matches {_query_clause(query, since)} in persisted history.'
            # Same answer whether the run is absent or out of scope: a distinct
            # message would tell the model which run ids exist in other conversations.
            return f"No persisted history for run '{run_id}'."
        if total_messages == 0:
            return _empty_corpus_message(conversation_id=conversation_id, query=query, since=since)

        return self._render_matches(query, sections, total_messages, since=since)

    def _resolve_conversation_id(self, ctx: RunContext[AgentDepsT]) -> str | None:
        # Fail closed. Filtering on `conversation_id is None` would match every
        # unlabelled run in the store, which is the exposure the scope exists to
        # prevent, so an unlabelled run searches nothing rather than everything.
        return ctx.conversation_id if self._scope == 'conversation' else None

    async def _search_source(
        self,
        source: SearchableHistorySource,
        query: str,
        run_id: str | None,
        conversation_id: str | None,
        *,
        since: str | None = None,
        since_dt: datetime | None = None,
    ) -> str:
        matches: Sequence[HistoryMatch]
        if since_dt is not None:
            if not _accepts_since(source.search):
                return 'This history source does not support filtering by `since`; search with `query` without `since`.'
            search_fn: Any = source.search
            matches = await search_fn(
                query,
                conversation_id=conversation_id,
                run_id=run_id,
                limit=self._max_matches,
                context_lines=self._context_lines,
                since=since_dt,
            )
        else:
            matches = await source.search(
                query,
                conversation_id=conversation_id,
                run_id=run_id,
                limit=self._max_matches,
                context_lines=self._context_lines,
            )
        cut: str | None = None
        if isinstance(matches, HistoryMatches) and (
            matches.total_messages is None or matches.searched_messages < matches.total_messages
        ):
            cut = _searched_note(matches.searched_messages, matches.total_messages)
        # Drop matches the source labeled with a conversation or run the search did not ask for.
        matches = [
            match
            for match in matches
            if (conversation_id is None or match.conversation_id == conversation_id)
            and (run_id is None or match.run_id is None or match.run_id == run_id)
        ][: self._max_matches]
        clause = _query_clause(query, since)
        if not matches:
            return f'No matches {clause} in {cut or "persisted history"}.'
        terms = frozenset(tokenize(query))
        results = [
            _excerpt_header(*_match_labels(match), first=match.first_index, count=len(match.messages))
            + _render_excerpt(match.messages, terms)
            for match in matches
        ]
        where = '' if cut is None else f' in {cut}'
        return f'Found {len(results)} match(es) {clause}{where}:\n\n' + '\n\n---\n\n'.join(results)

    def _describe_searched_scope(self, total_messages: int, scanned_messages: int) -> str:
        """Describe the scored corpus, warning once per toolset when the scan limit cut it."""
        if scanned_messages >= total_messages:
            return f'{total_messages} persisted messages'
        # Say the corpus was cut, so the model never reads "no matches" as "never said".
        searched = _searched_note(scanned_messages, total_messages)
        # The model sees the cut in the tool result; the developer who set up a long session does not,
        # so surface it once rather than on every truncated search. A `ConversationSearch` builds a
        # toolset per search, so it hands this flag in and reads it back.
        if not self._scan_limit_warned:
            self._scan_limit_warned = True
            warnings.warn(
                f'`ConversationSearch` scored the newest {scanned_messages} of '
                f'{total_messages} in-scope messages because max_scanned_messages='
                f'{self._max_scanned_messages}; older messages were not searched. Raise '
                'max_scanned_messages or pass a SqliteIndexedHistorySource to search the whole history.',
                UserWarning,
                stacklevel=2,
            )
        return searched

    def _render_matches(
        self, query: str, sections: list[Section], total_messages: int, *, since: str | None = None
    ) -> str:
        clause = _query_clause(query, since)
        searched = self._describe_searched_scope(total_messages, sum(len(section.index_lines) for section in sections))
        if not query.strip() and since is not None:
            recent = recent_windows(sections, limit=self._max_matches, context_lines=self._context_lines)
            if not recent:
                return f'No matches {clause} in {searched}.'
            results = [
                _excerpt_header(section.label, first=section.first_index + window.start, count=len(window))
                + _render_excerpt([section.messages[index] for index in window], frozenset())
                for section, window, _ in recent
            ]
            return f'Found {len(results)} match(es) {clause} in {searched}:\n\n' + '\n\n---\n\n'.join(results)

        # Rank on the untruncated index text so terms past the excerpt's cut stay
        # findable, then show excerpts cut around the query terms.
        matched, windows = rank_windows(
            query, sections, self._params, limit=self._max_matches, context_lines=self._context_lines
        )
        if not matched:
            return f'No matches {clause} in {searched}.'

        terms = frozenset(tokenize(query))
        results = [
            _excerpt_header(
                f'score: {score:.1f}', section.label, first=section.first_index + window.start, count=len(window)
            )
            + _render_excerpt([section.messages[index] for index in window], terms)
            for section, window, _, score in windows
        ]

        header = f'Found {len(results)} match(es) {clause} in {searched}:\n\n'
        return header + '\n\n---\n\n'.join(results)

    async def _load_sections(
        self,
        source: HistorySource,
        run_id: str | None,
        conversation_id: str | None,
        *,
        since: datetime | None = None,
    ) -> tuple[list[Section], int]:
        """The sections to score, newest `max_scanned_messages` only, and how many messages are in scope in total."""
        runs = await source.list_runs()
        if conversation_id is not None:
            runs = [run for run in runs if run.conversation_id == conversation_id]
        searched = runs if run_id is None else [run for run in runs if run.run_id == run_id]
        added: dict[str, list[ModelMessage]] = {}
        inherited: dict[str, int] = {}
        # Without this, each inherited message would be indexed once per later run, crowding `max_matches` with
        # copies. An inherited request that core gave a new instruction change in this run counts as new, and is
        # indexed whole: its other parts repeat once.
        seen: set[str] = set()
        for run in searched:
            messages = await source.run_history(run_id=run.run_id)
            keys = [[*part_hashes(message), *delta_keys(message)] for message in messages]
            inherited[run.run_id] = inherited_count(keys, seen)
            added[run.run_id] = messages[inherited[run.run_id] :]
        added = await without_rewritten_state(source, runs, added)
        loaded, fallbacks = _slice_runs(searched, added, inherited, since)
        if since is None:
            return newest_sections(loaded, self._max_scanned_messages)
        return newest_dated_sections(loaded, self._max_scanned_messages, fallbacks=fallbacks)
