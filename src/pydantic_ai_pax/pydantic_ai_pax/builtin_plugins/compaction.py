"""Keep long conversations inside the context window by summarizing older messages; adds /compact and /auto-compact.

The built-in `compaction` plugin: Code Puppy's compaction chain from harness, `/compact`, `/auto-compact` to
move its trigger, and a context gauge.

The chain is `FallbackCompaction` over `SummarizingCompaction` then `SlidingWindowCompaction`, so a
failed or over-budget summary degrades to truncation. `compact_now` drives the chain for `/compact`,
which raises a summary the model got wrong instead, so the user sees the summarizer's error. While the
`run.decision_model` setting names a model, `RelevanceCompaction` judged by it leads the automatic chain.
The `reset` strategy runs `ResetCompaction` alone instead, with a `WorkLog` the plugin also registers.
With `summarization`, core `NativeCompaction` leads the chain, and `/compact`
runs it through the conversation first: on a model that compacts on demand, the provider compacts; elsewhere,
or with a focus, it declines to the chain. With `in_context` on too, harness `InContextCompaction` comes before the
summary in the automatic chain, writing the record with the conversation's own model so it reads the prompt cache.
"""

import re
from collections.abc import Mapping, Sequence
from contextlib import AsyncExitStack, nullcontext
from contextvars import ContextVar
from dataclasses import dataclass, field
from decimal import Decimal
from functools import partial
from pathlib import Path
from typing import Literal, Self

import anyio.to_thread
from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    JsonValue,
    SerializerFunctionWrapHandler,
    field_serializer,
    field_validator,
    model_serializer,
    model_validator,
)

from pydantic_ai import ModelMessage, ModelRequestContext, ModelResponse, RunContext
from pydantic_ai.capabilities import (
    AbstractCapability,
    AgentCapability,
    CombinedCapability,
    CompactionRequest,
    CompactionResult,
    CompactionThreshold,
    NativeCompaction,
    on_event,
)
from pydantic_ai.exceptions import (
    FallbackExceptionGroup,
    ModelAPIError,
    UnexpectedModelBehavior,
    UsageLimitExceeded,
    UserError,
)
from pydantic_ai.messages import CompactionEndEvent
from pydantic_ai.models import Model
from pydantic_ai_harness.compaction import (
    ContextUsageMeasuredEvent,
    FallbackCompaction,
    InContextCompaction,
    RelevanceCompaction,
    ReportContextUsage,
    ResetCompaction,
    ResetNoticePart,
    SlidingWindowCompaction,
    SummarizingCompaction,
    compact_now,
    estimate_context_tokens,
    estimate_message_tokens,
)
from pydantic_ai_harness.compaction._fallback_window import (
    _FallbackWindowThreshold,  # pyright: ignore[reportPrivateUsage]
)
from pydantic_ai_harness.conversation_search import ConversationSearch, SnapshotStore
from pydantic_ai_harness.work_log import FileWorkLogStore, InMemoryWorkLogStore, WorkLog
from pydantic_ai_pax.builtin_plugins.coder_recall import conversation_source
from pydantic_ai_pax.builtin_plugins.work_logs import WORK_LOGS, SessionWorkLogStore, tasks_folder
from pydantic_ai_pax.commands import Command
from pydantic_ai_pax.models.claude_code import ACCOUNT as CLAUDE_AGENT_ACCOUNT
from pydantic_ai_pax.models.decision_model import decision_model
from pydantic_ai_pax.models.profiles import parse_model
from pydantic_ai_pax.plugins import (
    Conversation,
    ConversationChanged,
    ConversationDeleted,
    Plugin,
    PluginCatalog,
    PluginHost,
    SessionEnd,
    SessionStart,
    TaskProgress,
    enabled_settings,
)
from pydantic_ai_pax.plugins.menus import FieldRow, ModelFieldSource, SettingsMenu
from pydantic_ai_pax.runtime import agent_instrumentation
from pydantic_ai_pax.ui.menus import dialogs
from pydantic_ai_pax.ui.menus.field_menu import first_error, shown
from pydantic_ai_pax.ui.menus.menu_worker import require_terminal
from pydantic_ai_pax.ui.rendering.status import Status

_RETIRED = frozenset({'background_compaction', 'background_start'})

NAME = 'compaction'
"""The plugin's id, as `/plugins` lists it."""


class CompactionSettings(BaseModel):
    """What `/plugins add compaction pydantic_ai_pax.builtin_plugins.compaction '{...}'` may override."""

    model_config = ConfigDict(extra='forbid', frozen=True, strict=True)
    strategy: Literal['summarization', 'sliding_window', 'reset'] = Field(
        default='summarization',
        description='`summarization` summarises older messages and falls back to a sliding window; `sliding_window` '
        '(saved as `truncation`, its earlier name, which still loads) only drops '
        'them; `reset` clears the conversation without a model call and points the model at a work log of its '
        'earlier tool calls.',
    )

    @field_validator('strategy', mode='before')
    @classmethod
    def renamed_strategy(cls, value: object) -> object:
        """Read `truncation`, its earlier name, as `sliding_window`."""
        return 'sliding_window' if value == 'truncation' else value

    @field_serializer('strategy')
    def saved_strategy(self, value: str) -> str:
        """Save `sliding_window` as `truncation`, which every build sharing the settings database reads."""
        return 'truncation' if value == 'sliding_window' else value

    threshold: float = Field(
        default=0.85,
        gt=0,
        le=1,
        allow_inf_nan=False,
        description='Compact once the history exceeds this fraction of the context window. '
        'Ignored when threshold_tokens is set.',
    )
    threshold_tokens: int | None = Field(
        default=None,
        gt=0,
        description='Compact once the history exceeds this many tokens, instead of the threshold fraction. '
        'Unset uses the threshold.',
    )
    protected_tokens: int = Field(
        default=50_000,
        ge=0,
        description='Tokens of the most recent messages that are never compacted; /compact caps it at half. '
        '`reset` keeps the last two messages instead, and native and in-context compaction keep the turn being '
        'answered.',
    )
    context_window: int | None = Field(
        default=None,
        gt=0,
        description='Context window in tokens, when the catalog is wrong or silent. Unset resolves it from the model.',
    )
    summarization_model: str | None = Field(
        default=None, description='Model that writes the summary. Unset uses the model running the conversation.'
    )
    native: bool = Field(
        default=True,
        description='With `summarization`, have a model that compacts on demand (OpenAI Responses, Azure OpenAI, '
        "Anthropic) compact the history itself first, into the provider's opaque compaction instead of a visible "
        'summary. `/compact` with a focus still summarizes.',
    )
    in_context: bool = Field(
        default=False,
        description='With `summarization`, have the model running the conversation write the summary first, from '
        "the conversation's own request, so it reads the prompt cache; a failed or unusable one falls back to "
        '`summarization_model`. Only automatic compaction tries it, and it is cheaper only while the cache is warm.',
    )
    search_history: bool = Field(
        default=False,
        description="Search this conversation's saved history for what compaction dropped. Needs saved sessions; "
        "only takes effect when `coder`'s `conversation_search` is off.",
    )

    @model_validator(mode='before')
    @classmethod
    def _drop_background(cls, data: object) -> object:
        """Ignore the retired background-compaction settings, which declarations saved without tags can still hold."""
        return {key: value for key, value in data.items() if key not in _RETIRED} if isinstance(data, dict) else data  # pyright: ignore[reportUnknownVariableType]

    @model_serializer(mode='wrap')
    def _only_chosen(self, handler: SerializerFunctionWrapHandler) -> dict[str, JsonValue]:
        """Save only the settings someone chose, so menu edits never pin the other defaults."""
        dumped: dict[str, JsonValue] = handler(self)
        return {key: value for key, value in dumped.items() if key in self.model_fields_set}


THRESHOLD_TOKENS_FEATURE = 'compaction-threshold-tokens'
"""Builds without it would reject a saved `threshold_tokens`, so they drop it and compact at `threshold`."""

COMPACT_AT = 'compact_at'
"""The settings menu row that edits `threshold` and `threshold_tokens` together; not a setting itself."""

SEARCH_HISTORY_FEATURE = 'compaction-search-history'
"""Builds without it would reject a saved `search_history`, so they drop it."""

NATIVE_COMPACTION_FEATURE = 'compaction-native'
"""Builds without it would reject a saved `native`, so they drop it."""

IN_CONTEXT_COMPACTION_FEATURE = 'compaction-in-context'
"""Builds without it would reject a saved `in_context`, so they drop it."""

RESET_STRATEGY_FEATURE = 'compaction-reset'
"""Builds without it would reject a saved `strategy` of `reset`, so they drop it and summarize."""


def _was_reset(messages: Sequence[ModelMessage]) -> bool:
    """Whether a `reset` cleared this history: its notice stays in it, naming the work log's tools."""
    return any(isinstance(part, ResetNoticePart) for message in messages for part in message.parts)


def requirements(settings: CompactionSettings) -> Mapping[str, Sequence[str]]:
    """`CompactionPlugin.requires`, with `strategy` tagged only while it is `reset`, so builds without it keep the others."""
    if settings.strategy != 'reset':
        return CompactionPlugin.requires
    return {**CompactionPlugin.requires, 'strategy': [RESET_STRATEGY_FEATURE]}


class CompactionSource(ModelFieldSource[CompactionSettings]):
    """The compaction settings, one row each, saved through the validated model; empty input resets."""

    title = 'Compaction settings'

    def __init__(self, host: PluginHost[None]) -> None:
        super().__init__(host, CompactionSettings, title=self.title)
        self.host = host

    def rows(self) -> tuple[FieldRow, ...]:
        fields = CompactionSettings.model_fields

        def row(key: str, label: str, choices: tuple[str, ...] = (), *, note: str = '') -> FieldRow:
            default: JsonValue = fields[key].default
            description = fields[key].description or ''
            return FieldRow(
                key=key,
                label=label,
                description=f'{description} {note}' if note else description,
                default=shown(default),
                choices=choices,
                allow_custom=not choices,
            )

        owner = self._yielded_to()
        recall_note = f'Currently inactive while {owner} provides conversation search.' if owner is not None else ''
        inactive = 'Inactive: it applies only to the summarization strategy.'
        summarization_note = '' if self.settings.strategy == 'summarization' else inactive
        return (
            self._compact_at(),
            row('strategy', 'Strategy', ('summarization', 'sliding_window', 'reset')),
            row('protected_tokens', 'Protected tokens'),
            row('context_window', 'Context window'),
            row('summarization_model', 'Summarization model'),
            row('search_history', 'Search history', ('true', 'false'), note=recall_note),
            row('native', 'Native compaction', ('true', 'false')),
            row('in_context', 'In-context compaction', ('true', 'false'), note=summarization_note),
        )

    def _yielded_to(self) -> str | None:
        """Name of the loaded plugin currently superseding `search_history`, if any."""
        catalog = self.host.plugins
        if catalog is None:
            return None
        return next((info.yielded_to for info in catalog.listing() if info.name == self.host.name), None)

    def _compact_at(self) -> FieldRow:
        """`threshold` and `threshold_tokens` as one row: shares of the window to step through, or a token count."""
        settings = self.settings
        # A saved share the presets lack sits among them, in order; a saved token count follows them.
        fractions = sorted({*_PRESETS, *(() if settings.threshold_tokens is not None else (settings.threshold,))})
        shares = [_share(fraction) for fraction in fractions]
        current = _trigger_text(settings)
        window = self.host.status.window
        return FieldRow(
            key=COMPACT_AT,
            label='Compact at',
            description='When compaction runs: a share of the context window, such as 70%, which fits every '
            'model, or a token count, such as 150k, whatever the window.',
            default=_share(_DEFAULT_THRESHOLD),
            choices=(*shares, *(() if current in shares else (current,))),
            choice_labels={
                share: f'{share} - about {_thousands(round(window * fraction))} tokens'
                for share, fraction in zip(shares, fractions, strict=True)
            }
            if window
            else {},
        )

    def current(self, row: FieldRow) -> str:
        if row.key == COMPACT_AT:
            return _trigger_text(self.settings)
        return super().current(row)

    def updated(self, row: FieldRow, raw: str) -> CompactionSettings:
        if row.key == COMPACT_AT:
            return _with_trigger(self.settings, raw)
        return super().updated(row, raw)

    def apply(self, row: FieldRow, raw: str) -> str:
        settings = self.updated(row, raw)
        self.save(settings)
        if row.key == COMPACT_AT and (note := _beyond_window(settings, self.host.status.window)):
            return f'Saved {row.label}{note}.'
        if row.key == 'search_history' and settings.search_history and (owner := self._yielded_to()) is not None:
            return f'Saved {row.label} (inactive while {owner} provides conversation search).'
        return f'Saved {row.label}.'

    def reset(self, row: FieldRow) -> str:
        if row.key == COMPACT_AT:
            self.save(_with_trigger(self.settings, 'reset'))
            return f'Reset {row.label}.'
        return super().reset(row)


_TOKEN_COUNT = re.compile(r'(\d{1,3}(?:,\d{3})+|\d+(?:\.\d+)?)([km]?)', re.IGNORECASE)
"""A count, commas only between thousands, and an optional `k` or `m`: `150000`, `150,000`, `150k`, `1.5m`."""

_SUFFIXES = {'': 1, 'k': 1_000, 'm': 1_000_000}

_NOT_A_TRIGGER = 'Type a token count such as 150k, or a share of the window such as 70%.'

_PRESETS = (0.5, 0.6, 0.7, 0.8, 0.85, 0.9)
"""The shares of the window the Compact at row steps through."""

_DEFAULT_THRESHOLD: float = CompactionSettings.model_fields['threshold'].default


def _token_count(text: str) -> int:
    """`150000`, `150,000`, `150k` or `1.5m` as a token count; `ValueError` otherwise."""
    if (match := _TOKEN_COUNT.fullmatch(text)) is None:
        raise ValueError(_NOT_A_TRIGGER)
    # Decimal, so `4.1m` is exactly 4,100,000 rather than a float just under it.
    count = Decimal(match[1].replace(',', '')) * _SUFFIXES[match[2].lower()]
    if count != count.to_integral_value():
        raise ValueError('Type a whole number of tokens.')
    return int(count)


def _percent(text: str) -> float:
    """`70%` as `0.7`; `ValueError` otherwise."""
    try:
        return float(text[:-1]) / 100
    except ValueError:
        raise ValueError(_NOT_A_TRIGGER) from None


def _with_trigger(settings: CompactionSettings, value: str) -> CompactionSettings:
    """`settings` compacting at `value` (`70%`, `150k`, or `reset`); `ValueError` saying why it is not a trigger.

    Only a share other than the default is saved; the default share and `reset` clear it.
    """
    data: dict[str, JsonValue] = settings.model_dump(mode='json')
    data.pop('threshold_tokens', None)
    share = value.endswith('%')
    # The default share is saved as no choice, as reset is, so a later default still applies.
    if value.lower() == 'reset' or (share and _percent(value) == _DEFAULT_THRESHOLD):
        data.pop('threshold', None)
    elif share:
        data['threshold'] = _percent(value)
    else:
        data['threshold_tokens'] = _token_count(value)
    try:
        return CompactionSettings.model_validate(data)
    except ValueError as exc:
        raise ValueError('Type a share above 0% and up to 100%.' if share else first_error(exc)) from None


def _share(fraction: float) -> str:
    return f'{fraction * 100:g}%'


def _thousands(tokens: int) -> str:
    return f'{round(tokens / 1000):,}k'


def _trigger_text(settings: CompactionSettings) -> str:
    """The trigger as the Compact at row and `/auto-compact` take it typed: `70%`, `150k` or `1.5m`."""
    if (tokens := settings.threshold_tokens) is None:
        return _share(settings.threshold)
    if tokens >= 1_000_000 and tokens % 100_000 == 0:
        return f'{tokens / 1_000_000:g}m'
    return f'{tokens // 1000}k' if tokens % 1000 == 0 else str(tokens)


def _beyond_window(settings: CompactionSettings, window: int | None) -> str:
    """A note when the token count cannot trigger on this model, whose requests fail first; kept for a larger one."""
    tokens = settings.threshold_tokens
    if tokens is None or not window or tokens < window:
        return ''
    return f" (at or above this model's {_thousands(window)} window, so it will not trigger here)"


def _trigger(settings: CompactionSettings) -> str:
    if (tokens := settings.threshold_tokens) is not None:
        return f'above {tokens:,} tokens'
    return f'above {_share(settings.threshold)} of the context window'


def build_chain(
    config: CompactionSettings,
    *,
    work_log: WorkLog[None] | None = None,
    judge: Model | None = None,
    explicit: bool = False,
    summarization_model: Model | str | None = None,
    drop_summarizer: bool = False,
    summarization_capabilities: Sequence[AbstractCapability[None]] = (),
    judge_capabilities: Sequence[AbstractCapability[None]] = (),
) -> FallbackCompaction[None]:
    """Code Puppy's chain: summarise, and truncate when the summary fails or blows the usage limit.

    It compacts when compaction is requested: `build_threshold` requests it at `threshold_tokens` when
    set, else at `threshold` of the window. With a decision model as `judge`, `RelevanceCompaction` runs
    first, reducing steps with the summarizer (or, for `sliding_window`, by cutting their tool results) down
    to half the threshold. With `explicit`, for `/compact`, a summary the model got wrong
    (`UnexpectedModelBehavior`) is raised rather than truncated, so the user sees why their compaction
    didn't summarize. `/compact` passes no `judge`: `RelevanceCompaction` keeps a history that already
    fits its target, which would leave `/compact` nothing to do below the threshold.

    With `native` on and `summarization`, `NativeCompaction` leads, except for
    `/compact`, which asks the conversation for it first. With `in_context` on, `InContextCompaction` comes just
    before the summarizer in the automatic chain only: `/compact` summarizes, so a focus it is given is honoured.
    A `summarization_model` the caller resolved
    replaces the configured string; `drop_summarizer` leaves the sliding window, after the in-context record with
    `in_context` on.

    The `reset` strategy is `ResetCompaction` alone, pointing at `work_log`, the `WorkLog` registered on
    the agent: it calls no model, so no `judge` leads it and no failure of its own falls back to truncation.
    """
    fallback_on: tuple[type[Exception], ...] = (ModelAPIError, FallbackExceptionGroup, UsageLimitExceeded)
    if not explicit:
        fallback_on = (*fallback_on, UnexpectedModelBehavior)
    chain: list[AbstractCapability[None]]
    if config.strategy == 'reset':
        if work_log is None:
            raise ValueError('The `reset` strategy needs the `WorkLog` registered on the agent.')
        chain = [ResetCompaction(work_log)]
    else:
        summarizer = (
            None
            if config.strategy != 'summarization' or drop_summarizer
            else SummarizingCompaction[None](
                model=config.summarization_model if summarization_model is None else summarization_model,
                keep_tokens=config.protected_tokens,
                summarization_capabilities=summarization_capabilities,
            )
        )
        chain = _reducing_chain(
            config, summarizer, judge=judge, explicit=explicit, judge_capabilities=judge_capabilities
        )
    if _native(config) and not explicit:
        chain = [NativeFirst(), *chain]
    return FallbackCompaction(fallback_chain=chain, fallback_on=fallback_on)


def _reducing_chain(
    config: CompactionSettings,
    summarizer: SummarizingCompaction[None] | None,
    *,
    judge: Model | None,
    explicit: bool,
    judge_capabilities: Sequence[AbstractCapability[None]],
) -> list[AbstractCapability[None]]:
    """`build_chain` for `summarization` and `sliding_window`: relevance, in-context, summary, then sliding window."""
    chain: list[AbstractCapability[None]] = [SlidingWindowCompaction[None](keep_tokens=config.protected_tokens)]
    if summarizer is not None:
        chain = [summarizer, *chain]
    # It doesn't use `summarization_model`, so it stays when that model couldn't be built and the summary is dropped.
    if config.in_context and config.strategy == 'summarization' and not explicit:
        chain = [InContextCompaction[None](), *chain]
    if judge is not None:
        chain = [_relevance(config, judge, summarizer=summarizer, judge_capabilities=judge_capabilities), *chain]
    return chain


def _relevance(
    config: CompactionSettings,
    judge: Model,
    *,
    summarizer: SummarizingCompaction[None] | None,
    judge_capabilities: Sequence[AbstractCapability[None]],
) -> RelevanceCompaction[None]:
    """`RelevanceCompaction` judged by `judge`, reducing the history to half the threshold."""
    max_tokens = config.threshold_tokens
    max_fraction = config.threshold if max_tokens is None else None
    return RelevanceCompaction[None](
        judge,
        summarizer=summarizer,
        target_tokens=None if max_tokens is None else max(1, max_tokens // 2),
        target_fraction=None if max_fraction is None else max_fraction / 2,
        context_window=config.context_window,
        keep_tokens=max(config.protected_tokens, 1),  # It needs a tail; `protected_tokens` may be 0.
        judge_capabilities=judge_capabilities,
    )


_NATIVE_ONLY = ContextVar('_NATIVE_ONLY', default=False)
"""Set while `/compact` asks the conversation's agent for the provider's compaction alone."""


class _NotNative(Exception):
    """`/compact`'s provider compaction declined, failed or saved nothing: its explicit chain compacts instead."""


@dataclass
class NativeFirst(AbstractCapability[object]):
    """Core `NativeCompaction` leading the automatic chain, which ends the compaction instead under `_NATIVE_ONLY`.

    The conversation's agent holds the automatic chain, so `/compact` would otherwise fall through to it rather than
    to its own explicit chain.
    """

    native: NativeCompaction = field(default_factory=NativeCompaction)

    async def compact_history(self, ctx: RunContext[object], request: CompactionRequest) -> CompactionResult | None:
        if not _NATIVE_ONLY.get():
            return await self.native.compact_history(ctx, request)
        try:
            result = await self.native.compact_history(ctx, request)
        except (ModelAPIError, UnexpectedModelBehavior) as exc:
            raise _NotNative from exc
        if result is None or sum(estimate_message_tokens(result.messages)) >= sum(
            estimate_message_tokens(request.messages)
        ):
            raise _NotNative
        return result


def _native(config: CompactionSettings) -> bool:
    """Whether the provider's compaction comes first, in place of a summary."""
    return config.native and config.strategy == 'summarization'


def build_threshold(config: CompactionSettings) -> CompactionThreshold | _FallbackWindowThreshold:
    """Request compaction at `threshold_tokens` when set, else at `threshold` of the window.

    The window is `context_window` when set, else the model's, or 200k for a model that doesn't know its own.
    """
    if config.threshold_tokens is not None:
        return CompactionThreshold(tokens=config.threshold_tokens)
    if config.context_window is not None:
        return CompactionThreshold(fraction=config.threshold, context_window=config.context_window)
    return _FallbackWindowThreshold(fraction=config.threshold)


def configured_settings(plugins: PluginCatalog | None) -> CompactionSettings:
    """The `compaction` plugin's saved settings while it is on, for another plugin's agent; the defaults otherwise."""
    return enabled_settings(plugins, NAME, CompactionSettings) or CompactionSettings()


@dataclass
class _InheritForkWorkLog(AbstractCapability[None]):
    """Start a fork's work log from the log it was forked from, at the fork's first run.

    Pax tells no plugin about a fork, but a fork's history keeps the conversation ID of every message it copied.
    Not a `Hooks`, beside which code mode mounts nothing, since it can't tell which tools one checks.
    """

    logs: SessionWorkLogStore

    async def before_run(self, ctx: RunContext[None]) -> None:
        assert ctx.conversation_id is not None, 'every run resolves a conversation id at its start'
        await self.logs.inherit(ctx.conversation_id, ctx.messages)


@dataclass
class _WorkLogAfterAReset(AbstractCapability[None]):
    """With another strategy, `work_log` for a run whose history an earlier `reset` cleared.

    Its notice stays in the history, naming `search_work_log` and `read_work_log`, so the run keeps them.
    Code mode can't see what this builds before the run and trusts it, so it must bind no `FileSystem`,
    `Permissions` or tool guard.
    """

    work_log: AbstractCapability[None]

    async def for_run(self, ctx: RunContext[None]) -> AbstractCapability[None]:
        return await self.work_log.for_run(ctx) if _was_reset(ctx.messages) else self


@dataclass
class _ContextGauge(AbstractCapability[None]):
    """Show each request's size in the status row as it goes out; the response's reported usage replaces it."""

    status: Status
    threshold: float
    threshold_tokens: int | None = None

    @on_event(ContextUsageMeasuredEvent)
    async def _gauge(self, ctx: RunContext[None], event: ContextUsageMeasuredEvent) -> None:
        self.status.context_tokens = event.used_tokens
        # Without a response's reported usage, the reading counts characters and leaves out most tool
        # definitions, so a session's first request reads well under what the provider then reports.
        self.status.context_estimated = not any(
            isinstance(message, ModelResponse) and message.usage.input_tokens for message in ctx.messages
        )
        self.status.context_window = event.window_tokens if event.resolved else None
        if self.threshold_tokens is None:
            self.status.context_alert = event.fraction > self.threshold
        else:
            self.status.context_alert = event.used_tokens > self.threshold_tokens


@dataclass
class _RecordCompactionUsage(AbstractCapability[None]):
    """Record each compaction model response (summary or relevance judgement) as auxiliary usage."""

    conversation: Conversation

    async def after_model_request(
        self, ctx: RunContext[None], *, request_context: ModelRequestContext, response: ModelResponse
    ) -> ModelResponse:
        await self.conversation.record_usage('compaction', (response,), conversation_id=ctx.conversation_id)
        return response


@dataclass
class _RecordInContextUsage(AbstractCapability[None]):
    """Record an in-context compaction's record request as auxiliary usage, since its response stays out of history.

    `_RecordCompactionUsage` sees only the summary and judge agents' requests; this one reads the cost
    `InContextCompaction` reports on its `CompactionEndEvent`.
    """

    conversation: Conversation

    @on_event(CompactionEndEvent)
    async def _record(self, ctx: RunContext[None], event: CompactionEndEvent) -> None:
        record = event.record
        if record.handler != InContextCompaction.strategy_id:
            return
        response = ModelResponse(
            parts=[], usage=event.usage, model_name=record.model_name, provider_name=record.provider_name
        )
        await self.conversation.record_usage('compaction', (response,), conversation_id=ctx.conversation_id)


class CompactionPlugin(Plugin[CompactionSettings]):
    """Automatic compaction, a gauge of the remaining context, and `/compact [focus]`.

    Typed for `None` deps because `compact_now` runs the chain on a context with no deps;
    the strategies never read them, so the plugin works with any agent.
    """

    # Tags the settings, so a build without a feature uses the defaults instead of failing to load.
    requires = {
        'threshold_tokens': [THRESHOLD_TOKENS_FEATURE],
        'search_history': [SEARCH_HISTORY_FEATURE],
        'native': [NATIVE_COMPACTION_FEATURE],
        'in_context': [IN_CONTEXT_COMPACTION_FEATURE],
    }

    @classmethod
    def from_host(cls, host: PluginHost[None]) -> Self:
        return cls(host, host.settings(CompactionSettings, requires=requirements))

    def __init__(self, host: PluginHost[None], settings: CompactionSettings) -> None:
        super().__init__(host, settings)
        self._recorder: tuple[AbstractCapability[None], ...] = (_RecordCompactionUsage(host.conversation),)
        database = host.settings_database
        # Kept with the saved conversations, whatever the strategy, so deleting one deletes its log. A host that saves
        # none, such as `pax acp`, would never delete a log's file.
        self._work_logs_folder = None if database is None or host.sessions is None else database.with_name(WORK_LOGS)
        self._work_logs = None if self._work_logs_folder is None else FileWorkLogStore(self._work_logs_folder)
        self._memory_logs = InMemoryWorkLogStore()
        """Conversations' logs where `_work_logs` is `None`."""
        self._logs = SessionWorkLogStore(
            self._work_logs or self._memory_logs,
            task_files=lambda conversation_id: (
                InMemoryWorkLogStore()
                if (folder := self._tasks_folder(conversation_id)) is None
                else FileWorkLogStore(folder)
            ),
            shown=lambda: host.conversation.conversation_id,
            tasks=lambda: () if (tasks := host.tasks) is None else {task.id for task in tasks.listing()},
        )
        self.work_log: WorkLog[None] = WorkLog(self._logs)
        """The log of the model's tool calls that `reset` points at, in memory on a host that saves no conversations.

        Bound while the strategy is `reset`, and with another strategy for a conversation an earlier `reset` cleared,
        whose notice still names its tools.
        """
        self.chain = build_chain(settings, work_log=self.work_log, summarization_capabilities=self._recorder)
        self._models = AsyncExitStack()
        self._summarization_model: Model | str | None = None
        """The summarization model `prepare` resolved for a plain `claude-agent:` name, else unset to use the setting."""
        self._summarization_off = False
        """Whether resolving that name failed, leaving the sliding window, after the in-context record with `in_context`."""

    async def prepare(self) -> None:
        if self.settings.strategy == 'reset':  # A reset calls no model: no judge leads it.
            return
        judge: Model | None = None
        try:
            judge = await decision_model(self.host, self._models)
        except UserError as exc:  # Compaction keeps working without relevance compaction.
            self.host.warn(f'Relevance compaction is off: {exc}')
        await self._resolve_summarizer()
        if judge is not None or self._summarization_model is not None or self._summarization_off:
            self.chain = build_chain(
                self.settings,
                judge=judge,
                summarization_model=self._summarization_model,
                drop_summarizer=self._summarization_off,
                summarization_capabilities=self._recorder,
                judge_capabilities=self._recorder,
            )

    async def _resolve_summarizer(self) -> None:
        """Resolve a plain `claude-agent:NAME` summarization model through the host's resolver.

        Profile (`provider@profile:model`), pool (`provider@*:model`) and `chain:` names stay raw
        strings: core's `infer_model` rejects them with `Unknown model`.
        """
        if self.settings.strategy != 'summarization' or (name := self.settings.summarization_model) is None:
            return
        try:
            ref = parse_model(name)
        except ValueError:
            return
        if ref.provider != CLAUDE_AGENT_ACCOUNT or ref.profile is not None:
            return
        try:
            resolved = await self.host.resolve_model(name)
        except UserError as exc:  # Compaction keeps working without a summary.
            self.host.warn(f'Summarization is off: {exc}')
            self._summarization_off = True
            return
        self._summarization_model = (
            await self._models.enter_async_context(resolved) if isinstance(resolved, Model) else resolved
        )

    def get_capabilities(self) -> Sequence[AgentCapability[None]]:
        reset = self.settings.strategy == 'reset'
        return (
            *((self.work_log,) if reset else ()),
            build_threshold(self.settings),
            self.chain,
            ReportContextUsage(context_window=self.settings.context_window, measure_after_compaction=True),
            _ContextGauge(
                status=self.host.status,
                threshold=self.settings.threshold,
                threshold_tokens=self.settings.threshold_tokens,
            ),
            *self._history_search(),
            *((_RecordInContextUsage(self.host.conversation),) if self.settings.in_context else ()),
            _InheritForkWorkLog(self._logs)
            if reset
            else _WorkLogAfterAReset(CombinedCapability[None]([self.work_log, _InheritForkWorkLog(self._logs)])),
        )

    def _history_search(self) -> tuple[ConversationSearch[None], ...]:
        """With `search_history` on, a search over the steps this conversation saved, where compaction keeps the originals.

        Only the conversation's own runs are searched, never another session's. Without saved sessions there is
        nothing to search, so nothing is added.
        """
        store = self.host.conversation.step_store
        if not self.settings.search_history or not isinstance(store, SnapshotStore):
            return ()
        return (ConversationSearch(conversation_source(store), scope='conversation'),)

    def get_commands(self) -> Sequence[Command]:
        return (
            Command(
                name='compact',
                description='Compact the conversation so far; add words to say what the summary must keep',
                handler=self._compact,
                raw=True,
                ahead=True,
                live=True,
            ),
            Command(
                name='auto-compact',
                description='Choose when compaction runs, or set it: a share of the window (70%) or tokens (150k)',
                handler=self._auto_compact,
                during_turn=True,
                ahead=True,
                complete=lambda args: ('150k', '70%', 'reset') if len(args) <= 1 else (),
            ),
        )

    async def _auto_compact(self, args: list[str]) -> str:
        if len(args) > 1:
            raise ValueError('Give one value: /auto-compact 150k, /auto-compact 70%, or /auto-compact reset.')
        plugins = self.host.plugins
        if not args:
            if plugins is None or not self._terminal():
                return (
                    f'Auto-compaction runs {_trigger(self.settings)}. Change it with /auto-compact 70%, 150k or reset, '
                    'or in the compaction settings.'
                )
            # The settings menu `/plugins configure compaction` opens; the plugin loads again if it changed.
            messages = await plugins.edit_settings(self.host.name, dialogs.run_settings_menu)
            return '\n'.join(messages) or f'Auto-compaction unchanged: it runs {_trigger(self.settings)}.'
        try:
            settings = _with_trigger(self.settings, args[0])
        except ValueError as exc:
            raise ValueError(f'/auto-compact {args[0]}: {exc}') from None
        # Compared as saved, so `150k` over a saved 150000 changes nothing, and reset still drops a pinned default.
        if settings.model_dump(mode='json') == self.settings.model_dump(mode='json'):
            return f'Auto-compaction unchanged: it runs {_trigger(settings)}.'
        if plugins is None:
            raise ValueError('/auto-compact needs a Pax session; use /plugins configure compaction.')
        # Loads the plugin again, so the next turn runs the new chain; this instance is unloaded.
        window = self.host.status.window
        await plugins.save_settings(self.host.name, settings)
        return f'Auto-compaction now runs {_trigger(settings)}{_beyond_window(settings, window)}.'

    def _terminal(self) -> bool:
        """Whether the settings menu can open here: a terminal, and not a surface that refuses one, as the web UI does."""
        if not self.host.console.is_terminal:
            return False
        try:
            require_terminal()
        except ValueError:
            return False
        return True

    def settings_menu(self) -> SettingsMenu:
        return SettingsMenu(source=CompactionSource(self.host))

    async def on_conversation_changed(self, event: ConversationChanged) -> None:
        if self._work_logs is not None:
            # Another session or Pax may have appended to its log since this one did: read the log's keys again.
            self._work_logs.forget(event.conversation_id)
        await self._inherit_work_log()

    async def on_session_start(self, event: SessionStart) -> None:
        if self.settings.strategy == 'reset' and (folder := self._work_logs_folder) is not None:
            # Owner-only before a task's folder is made inside it, as `mkdir` leaves the parents it makes open.
            await anyio.to_thread.run_sync(partial(folder.mkdir, mode=0o700, parents=True, exist_ok=True))
        await self._inherit_work_log()

    def _tasks_folder(self, conversation_id: str) -> Path | None:
        """The folder of the work logs of the tasks a conversation started, beside its own log."""
        folder = self._work_logs_folder
        return None if folder is None else tasks_folder(folder, conversation_id)

    async def _inherit_work_log(self) -> None:
        """Start a fork's work log as soon as the session shows it, while its source is still saved."""
        conversation = self.host.conversation
        if self.settings.strategy == 'reset' or _was_reset(conversation.messages):
            await self._logs.inherit(conversation.conversation_id, conversation.messages)

    async def on_conversation_deleted(self, event: ConversationDeleted) -> None:
        """Stop writing the conversation's work logs, which the session deletes once plugins have heard."""
        self._logs.discard(event.conversation_id, deleted=event.reason == 'deleted')
        if self._work_logs is not None:
            self._work_logs.forget(event.conversation_id)
        else:
            self._memory_logs.discard(event.conversation_id)

    async def on_task_progress(self, event: TaskProgress) -> None:
        """Keep a task's work log with the conversation that started it, decided as the task starts."""
        if event.task.status == 'running':
            self._logs.task_started(event.task.id)

    async def on_session_end(self, event: SessionEnd) -> None:
        self.host.status.context_window = None
        self.host.status.context_alert = False
        await self._models.aclose()

    async def _compact_natively(self, before: list[ModelMessage], model: Model | str) -> str | None:
        """`/compact` with the provider's compaction, or `None` to leave it to the chain.

        It runs through the conversation's agent, so the request reads the prompt cache its last turn wrote.
        """
        if not (_native(self.settings) and _compacts_natively(model)):
            return None
        conversation = self.host.conversation
        token = _NATIVE_ONLY.set(True)
        try:
            # An agent without this plugin's chain, such as a `Transcript`'s, gets it from `capabilities`.
            await conversation.compact_history(capabilities=[NativeFirst()])
        except _NotNative:
            return None
        finally:
            _NATIVE_ONLY.reset(token)
        return _compacted(before, conversation.messages)

    async def _compact(self, args: list[str]) -> str:
        conversation = self.host.conversation
        before = conversation.messages
        if not before:
            return 'Nothing to compact: the conversation is empty.'
        model = await conversation.resolved_model()
        if model is None:
            raise ValueError('Choose a model first: /set model <Tab>')
        # The agent's own model (no model chosen) isn't ours to close: a run or task may be using it.
        async with model if conversation.model is not None and isinstance(model, Model) else nullcontext(model):
            # Counted as the provider reported them, so thinking returned without text is not missed.
            tokens = sum(estimate_message_tokens(before))
            focus = ' '.join(args) or None
            if focus is None and (notice := await self._compact_natively(before, model)) is not None:
                return notice
            # Cap the protected target at half the history: a conversation just over the protected tail
            # would otherwise trade a sliver of its head for a summary plus the kept first prompt, and grow.
            # The kept messages can still exceed it by the whole message that crosses it.
            tail = min(self.settings.protected_tokens, tokens // 2)
            chain = build_chain(
                self.settings.model_copy(update={'protected_tokens': tail}),
                work_log=self.work_log,
                explicit=True,
                summarization_model=self._summarization_model,
                drop_summarizer=self._summarization_off,
                summarization_capabilities=self._recorder,
            )
            after = await compact_now(
                chain,
                before,
                model=model,
                focus=focus,
                conversation_id=conversation.conversation_id,
                tracer=agent_instrumentation.tracer(),
            )
        remaining = sum(estimate_message_tokens(after))
        if remaining >= tokens:
            return 'Nothing to compact: compacting would not make the conversation smaller.'
        await conversation.commit_messages(after)
        return _compacted(before, after)


def _compacts_natively(model: Model | str) -> bool:
    """Whether `NativeCompaction` would compact on `model`, so `/compact` asks the conversation's agent for it."""
    if not isinstance(model, Model):
        return False
    try:
        return model.profile.get('supports_compaction_on_demand', False)
    except NotImplementedError:  # A `FallbackModel` has no profile of its own.
        return False


def _compacted(before: Sequence[ModelMessage], after: Sequence[ModelMessage]) -> str:
    """`/compact`'s report, with the saving measured against the status row's figure."""
    tokens = sum(estimate_message_tokens(before))
    remaining = sum(estimate_message_tokens(after))
    # The status row's figure, which the per-message counts exceed when requests sent less than the history
    # holds (tool results cleared per request), but which still measures the old history after a compaction.
    context = min(estimate_context_tokens(before), tokens)
    compacted = f'Compacted {len(before)} messages down to {len(after)}'
    if remaining >= context:
        return f'{compacted}.'
    return f'{compacted}; about {context - remaining:,} of {context:,} tokens saved.'
