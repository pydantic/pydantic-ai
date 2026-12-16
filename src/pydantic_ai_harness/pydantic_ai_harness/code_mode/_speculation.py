"""Speculative launch of sandboxed tool calls while `run_code` arguments stream.

Implements the streaming half of speculative programmatic tool calling (sPTC,
<https://alexzhang13.github.io/blog/2026/spec-ptc/>) for `CodeMode`: while the model is still
emitting the `run_code` tool call, the partial `code` argument is decoded from the accumulated
JSON and scanned for calls to eligible sandbox functions whose arguments are all literals. Those
calls launch immediately as tasks; when the completed snippet later executes and dispatches the
same call, the in-flight task is adopted instead of starting the tool cold.

The other half of the trick, overlapping independent calls with each other during execution,
already exists: `MontyExecutor` defers external calls as futures and only forces them when the
sandbox needs the value.

Scope is deliberately the blog's "Case 1" (all-literal arguments). Calls whose arguments carry
dependencies would need a shadow interpreter to materialize values.

Only eligible tools are ever launched early. Launching early is observationally equivalent to
the normal call only for tools without side effects, so eligibility is an explicit promise: the
user's allowlist, or the tools' own declarations. Speculated calls run through the same nested
`ToolManager` path as cold calls, so tool hooks fire at launch time rather than at adoption time.
"""

from __future__ import annotations

import ast
import asyncio
import re
import time
from collections import deque
from collections.abc import Callable, Coroutine, Generator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass, field, replace
from typing import Annotated, Any, Generic, Literal

from pydantic import Strict, TypeAdapter, ValidationError
from typing_extensions import TypedDict

from pydantic_ai.exceptions import UsageLimitExceeded, UserError
from pydantic_ai.in_flight import InFlightWork
from pydantic_ai.messages import (
    AgentStreamEvent,
    PartDeltaEvent,
    PartEndEvent,
    PartStartEvent,
    ToolCallPart,
    ToolCallPartDelta,
)
from pydantic_ai.tool_manager import ToolManager
from pydantic_ai.tools import AgentDepsT, RunContext, ToolDefinition
from pydantic_ai.toolsets.abstract import AbstractToolset, ToolsetTool
from pydantic_ai_harness._code_tools import NestedCallOutcome, run_nested_call, schema_arg_names
from pydantic_ai_harness._warn import warn_callable_renamed
from pydantic_ai_harness.code_mode._events import (
    SpeculativeCallClaimedEvent,
    SpeculativeCallEvictedEvent,
    SpeculativeCallLaunchedEvent,
    SpeculativeCallMissedEvent,
    SpeculativeCallSettledEvent,
    SpeculativeCodeUpdateEvent,
)
from pydantic_ai_harness.code_mode._parts import RUN_CODE_TOOL_NAME
from pydantic_ai_harness.code_mode._streaming import (
    CANCEL_TIMEOUT_SECONDS,
    MAX_SCAN_CHARS,
    MAX_SCAN_WORK_CHARS,
    closed_statements,
    decode_partial_args,
    parse_code,
)
from pydantic_ai_harness.code_mode._toolset import RunCodeExecution, global_mode_is_sequential
from pydantic_ai_harness.guardrails._capability import input_guardrails_allow

MAX_SPECULATIONS_PER_PART = 32
"""Upper bound on early launches per streamed `run_code` part.

Wrong-branch conditionals and rewritten lines make some speculations garbage; the cap bounds
how much garbage one part can start. Adoption is unaffected once a call is in flight.
"""

SpeculationAllowlist = frozenset[str] | Literal['declared']
"""Original tool names the user declared side-effect free, or `'declared'` to trust the tools'
own definitions (see `declares_speculation_safety`)."""


@dataclass(kw_only=True)
class SpeculationStats:
    """Aggregate speculation counters, shared across the runs of one `CodeMode` instance."""

    launched: int = 0
    """Calls started early from partial code."""

    adopted: int = 0
    """Early calls whose result the executing snippet actually claimed."""

    evicted: int = 0
    """Early calls cancelled or discarded without being claimed."""


@dataclass(kw_only=True)
class SpeculativeCall:
    """One in-flight early launch, waiting to be claimed by the executing snippet."""

    sandbox_name: str
    original_name: str
    kwargs: dict[str, object]
    launch_id: str
    started_at: float
    unsafe_epoch: int
    """The coordinator's `unsafe_epoch` at launch; the launch is claimable only while it is unchanged."""
    settled_at: float | None = None
    settle_emitted: bool = False
    work: InFlightWork[None] = field(init=False)
    """The run's registry handle on the launch, set right after `start()`; the registry owns the task."""
    outcome: NestedCallOutcome | None = field(default=None, init=False)
    """How the launch settled, kept here because the handle only exposes it by awaiting.

    Stays `None` while running, when cancelled and when the call raised `panic`, so a cancelled launch
    still reads as pending.
    """
    panic: BaseException | None = field(default=None, init=False)
    """A failure that isn't an `Exception`, such as a native panic, which the claiming dispatch raises as a
    cold call would. `NestedCallOutcome.error` only holds what the sandbox sees at the call site."""

    def done(self) -> bool:
        """Whether the launch has settled, however it ended."""
        # `settled_at` is set by the launch itself, the handle's state only follows a loop iteration later.
        return self.settled_at is not None or self.work.state != 'running'

    def settled_state(self) -> Literal['pending', 'ready', 'failed']:
        """Where this launch currently stands, for settled and eviction events."""
        if self.panic is not None:
            return 'failed'
        if self.outcome is None:
            return 'pending'
        return 'failed' if self.outcome.error is not None else 'ready'

    def elapsed_ms(self) -> float:
        """Wall-clock from launch until settled, or until now while still running."""
        end = self.settled_at if self.settled_at is not None else time.perf_counter()
        return (end - self.started_at) * 1000


@dataclass(kw_only=True)
class _StepIngredients(Generic[AgentDepsT]):
    """Everything the launcher needs to run a nested call, stashed by the toolset each step."""

    wrapped: AbstractToolset[AgentDepsT]
    wrapped_tools: dict[str, ToolsetTool[AgentDepsT]]
    sanitized_to_original: dict[str, str]
    eligible: frozenset[str]
    """Sandbox (possibly sanitized) names that may launch early this step."""


@dataclass(kw_only=True)
class _PartWatch:
    """Accumulated state for one streamed `run_code` tool call part."""

    tool_call_id: str
    run_step: int
    """The model step that produced the part; launches survive one retry step, then retire."""

    args_text: str = ''
    args_dict: dict[str, Any] | None = None
    halted: bool = False
    """Set once the streamed prefix outgrew the host-side scan budget; the part stays whole
    until dispatch, where the execution prefetch still covers it."""

    scan_work_chars: int = 0
    closed_count: int = 0
    scanned_newlines: int = -1
    """Newline count of the code at the last full scan.

    Statements only close on line boundaries, so the parse work is skipped for the many deltas
    that arrive within a line; they still produce a code-update event, just without reparsing.
    """

    demanded: dict[str, int] = field(default_factory=dict[str, int])
    """Occurrences of each `(function, arguments)` key seen in this part's streamed code.

    Launches are deduplicated against calls already in flight (typically a failed attempt's
    surviving launches), so a retry claims instead of relaunching. Multiplicity within the part
    stays exact: the Nth occurrence launches once N exceeds the in-flight count.
    """

    launched: int = 0
    calls: dict[str, deque[SpeculativeCall]] = field(default_factory=dict[str, deque[SpeculativeCall]])
    """FIFO per canonical key: the k-th identical dispatch claims the k-th launch, so results of a
    nondeterministic tool called twice with the same arguments are never collapsed."""

    hits: int = 0
    misses: int = 0
    hidden_ms: float = 0.0
    """Launch-to-claim wall-clock summed over hits: latency the snippet did not wait for."""


def _canonical(value: Any) -> object:
    """A type-tagged, order-normalized form of a literal value whose `repr` is injective.

    JSON was not enough: it coerces `{1: 'x'}` and `{'1': 'x'}` to the same text and rejects
    tuple keys outright. Tagging every node with its type keeps `1`, `1.0`, `True`, and `'1'`
    apart, and sorting unordered containers by the `repr` of their members makes the form
    independent of construction order while staying comparable across mixed member types.
    """
    # Same idiom as `_preview`: `isinstance` narrows to an unparameterized container, so the
    # elements are read through an unnarrowed alias to keep them typed.
    raw: Any = value
    if isinstance(value, dict):
        items = [(_canonical(key), _canonical(item)) for key, item in raw.items()]
        return ('dict', tuple(sorted(items, key=repr)))
    if isinstance(value, (set, frozenset)):
        return (type(raw).__name__, tuple(sorted((_canonical(member) for member in raw), key=repr)))
    if isinstance(value, (list, tuple)):
        return (type(raw).__name__, tuple(_canonical(element) for element in raw))
    return (type(raw).__name__, value)


def _canonical_key(sandbox_name: str, kwargs: dict[str, object]) -> str:
    """Claim identity for one concrete call: both launch and claim hash through here."""
    return repr((sandbox_name, _canonical(kwargs)))


_StrictBool = Annotated[bool, Strict()]
"""A declaration counts only when it is literally `True`, not a truthy stand-in."""


class _MCPSafetyHints(TypedDict, total=False):
    """The MCP tool annotations that vouch for early execution, as they arrive in tool metadata."""

    readOnlyHint: _StrictBool


class _SafetyDeclarations(TypedDict, total=False):
    """The tool metadata keys `speculate='declared'` reads; unrelated keys are ignored."""

    read_only: _StrictBool
    annotations: _MCPSafetyHints


_SAFETY_ADAPTER = TypeAdapter(_SafetyDeclarations)


def declares_speculation_safety(tool_def: ToolDefinition) -> bool:
    """Whether a tool's own definition presents evidence that early execution is safe.

    Two channels: first-party tools set `metadata={'read_only': True}` on the `Tool`, and MCP
    servers publish the `readOnlyHint` tool annotation, which arrives under
    `metadata['annotations']`. Idempotence is deliberately not evidence: an idempotent delete
    still deletes, and a launch from an untaken branch would run it. Hints are the server's
    claim, not a proof; `speculate='declared'` extends them the trust an explicit allowlist
    places in the user.

    The key vocabulary tracks pydantic-ai's tool behavior annotations (pydantic/pydantic-ai#6344,
    catalogued in pydantic/pydantic-ai#7955), so a first-class `ToolDefinition` field with this
    name would already be in use here.
    """
    try:
        declared = _SAFETY_ADAPTER.validate_python(tool_def.metadata or {})
    except ValidationError:
        return False
    return bool(declared.get('read_only') or declared.get('annotations', {}).get('readOnlyHint'))


_SKIP_CONTAINERS = (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef, ast.Lambda)


def _iter_calls(node: ast.AST) -> list[ast.Call]:
    """Collect `ast.Call` nodes in execution position, skipping bodies that don't run yet.

    `def`/`class`/`lambda` bodies execute only when later invoked, usually with non-literal
    arguments, so calls inside them are excluded. Conditional and loop bodies are included:
    launching a pure call from a branch that never runs wastes the call but stays correct,
    since unclaimed launches are evicted.
    """
    found: list[ast.Call] = []
    if isinstance(node, ast.Call):
        found.append(node)
    for child in ast.iter_child_nodes(node):
        if isinstance(child, _SKIP_CONTAINERS):
            continue
        found.extend(_iter_calls(child))
    return found


@dataclass(kw_only=True)
class _ExtractedCall:
    """One speculatable call read off the code, with the launching statement's line span."""

    sandbox_name: str
    kwargs: dict[str, object]
    line_start: int
    line_end: int


def _literal_calls(statements: Sequence[ast.stmt], eligible: frozenset[str]) -> list[_ExtractedCall]:
    """Extract eligible sandbox calls whose arguments are entirely keyword literals."""
    out: list[_ExtractedCall] = []
    for statement in statements:
        if isinstance(statement, _SKIP_CONTAINERS):
            # A top-level `def`/`class` statement only defines; its body (and even its
            # decorators, conservatively) runs later, if ever.
            continue
        for call in _iter_calls(statement):
            func = call.func
            if not isinstance(func, ast.Name) or func.id not in eligible:
                continue
            kwargs = _literal_kwargs(call, func.id)
            if kwargs is None:
                continue
            out.append(
                _ExtractedCall(
                    sandbox_name=func.id,
                    kwargs=kwargs,
                    line_start=statement.lineno,
                    line_end=statement.end_lineno or statement.lineno,
                )
            )
    return out


def _literal_kwargs(call: ast.Call, name: str) -> dict[str, object] | None:
    """Return the call's arguments as literal keyword values, or `None` if any are not.

    Positional arguments are never speculated: the sandbox rejects them at execution time, so an
    early launch would run a call the real snippet cannot claim.
    """
    if not isinstance(call.func, ast.Name) or call.func.id != name or call.args:
        return None
    kwargs: dict[str, object] = {}
    for keyword in call.keywords:
        if keyword.arg is None:
            return None
        try:
            kwargs[keyword.arg] = ast.literal_eval(keyword.value)
        except ValueError:
            return None
    return kwargs


def _close_paren(code: str, start: int, stop: int) -> int | None:
    """Return the index just past the paren that closes `code[start]`, or `None` if still open at `stop`.

    A small scanner rather than a parse: the enclosing statement is usually incomplete, so only
    the call expression itself can be balanced. Tracks nesting across all bracket kinds and skips
    string literals (with escapes); the extracted span is verified by `ast.parse` afterwards, so
    the scanner only has to find a plausible end, not validate syntax.
    """
    depth = 0
    quote: str | None = None
    i = start
    while i < stop:
        ch = code[i]
        if quote is not None:
            if ch == '\\':
                i += 2
                continue
            if ch == quote:
                quote = None
        elif ch in '"\'':
            quote = ch
        elif ch in '([{':
            depth += 1
        elif ch in ')]}':
            depth -= 1
            if depth == 0:
                return i + 1
        i += 1
    return None


def _text_literal_calls(code: str, eligible: frozenset[str], budget: int) -> tuple[list[_ExtractedCall], int]:
    """Extract complete eligible calls straight from streamed text, closed statement or not.

    This is what makes launches fire as soon as a call finishes streaming: `_literal_calls` only
    sees statements the line-conservative scanner has closed, which for a call inside a compound
    statement (an `if`/`else` arm) can trail the call's own text by many lines. Here a call is
    launchable once its closing paren has streamed, wherever its statement stands.

    Text-level extraction cannot see context, so a call spelled inside a string literal, a
    comment, or a `def` body can launch too. Those launches waste a pure call and are evicted at
    completion; the `def`/attribute lookbehind filters the two cheap-to-catch shapes.

    Also returns the characters the paren scanner walked, so the caller can charge it against
    the scan budget. Nested calls make the walks overlap, so their sum can grow quadratically with
    nesting depth; the walks stop once they pass `budget`, so a scan that exhausts the budget does
    at most `budget` of that work before the caller halts it. Per name, everything else here is
    linear in `len(code)`.
    """
    out: list[_ExtractedCall] = []
    walked = 0
    for name in eligible:
        calls, name_walked = _text_literal_calls_to(code, name, budget - walked)
        out.extend(calls)
        walked += name_walked
        if walked > budget:
            break
    return out, walked


_DEF_KEYWORD = re.compile(r'\bdef')


def _text_literal_calls_to(code: str, name: str, budget: int) -> tuple[list[_ExtractedCall], int]:
    """`_text_literal_calls` for the calls to one function `name`.

    Each match only reads the whitespace before it and its own span, never the whole prefix:
    rescanning the prefix per match would make one scan quadratic in `len(code)`.
    """
    out: list[_ExtractedCall] = []
    walked = 0
    newlines = 0
    newlines_counted_to = 0
    for match in re.finditer(rf'\b{re.escape(name)}\s*\(', code):
        start = match.start()
        # The whitespace before a match ends at the previous match's `(` at the latest, so these
        # backward walks never overlap.
        lookbehind = start
        while lookbehind and code[lookbehind - 1].isspace():
            lookbehind -= 1
        if code.endswith('.', 0, lookbehind) or _DEF_KEYWORD.match(code, max(lookbehind - 3, 0), lookbehind):
            continue
        end = _close_paren(code, match.end() - 1, min(len(code), start + budget - walked))
        if end is None:
            # Every later occurrence sits inside this still-open call, so none of them is a
            # launchable top-level call yet; stopping here keeps one scan linear. A walk cut
            # short by the budget lands here too, and its charge exceeds what was left.
            walked += len(code) - start
            break
        walked += end - start
        try:
            expression = parse_code(code[start:end], mode='eval')
        except (SyntaxError, ValueError, RecursionError, MemoryError):
            # Same set `closed_statements` guards: a NUL character is a `ValueError`, not
            # a `SyntaxError`, and adversarial nesting can exhaust the parser.
            continue
        if not isinstance(expression.body, ast.Call):
            continue  # pragma: no cover - a `name(...)` span that parses is always a Call
        kwargs = _literal_kwargs(expression.body, name)
        if kwargs is None:
            continue
        newlines += code.count('\n', newlines_counted_to, start)
        newlines_counted_to = start
        out.append(
            _ExtractedCall(
                sandbox_name=name,
                kwargs=kwargs,
                line_start=newlines + 1,
                line_end=newlines + code.count('\n', start, end) + 1,
            )
        )
    return out, walked


@dataclass(kw_only=True)
class SpeculationCoordinator(Generic[AgentDepsT]):
    """Per-run speculation store shared between the stream watcher and `run_code` dispatch.

    `CodeMode` creates one per run and hands it to its `CodeModeToolset`. The toolset's
    `observe_stream_event` feeds streamed `run_code` argument deltas in; its dispatch path claims
    matching in-flight calls out. Events are emitted through the `RunContext` each side holds.
    """

    allowlist: SpeculationAllowlist
    stats: SpeculationStats
    launch_cap: int = MAX_SPECULATIONS_PER_PART
    """Most launches one `run_code` part may start; `CodeMode` lowers it to its `max_tool_calls`.

    Launches are host tasks the snippet has not asked for yet, so they cannot reserve from the
    part's nested-call budget; capping them at that budget bounds the total either way.
    """

    _step: _StepIngredients[AgentDepsT] | None = field(default=None, init=False)
    _parts: dict[str, _PartWatch] = field(default_factory=dict[str, _PartWatch], init=False)
    _index_to_part: dict[int, str] = field(default_factory=dict[int, str], init=False)
    _run_step: int | None = field(default=None, init=False)
    _tool_part_indexes: set[int] = field(default_factory=set[int], init=False)
    _unsafe_epoch: int = field(default=0, init=False)
    _abandoned: set[asyncio.Task[None]] = field(default_factory=set[asyncio.Task[None]], init=False)
    """Launches that outlived their cancel budget, held so they aren't garbage-collected while still running."""

    @contextmanager
    def unsafe_call(self) -> Generator[None]:
        """Bracket a call to a tool that is not eligible, nested in `run_code` or native.

        The epoch moves on both edges, so a launch that started before or during such a call is
        never claimed after it: the launch may have read state the call changes. The text-level
        ordering barrier only saves wasted launches; this keeps adoption correct when code reaches
        the tool without spelling its call (a helper from an earlier snippet), and when a retry
        would claim a failed attempt's launch after a native write.
        """
        self._unsafe_epoch += 1
        try:
            yield
        finally:
            self._unsafe_epoch += 1

    def stash_step(
        self,
        *,
        wrapped: AbstractToolset[AgentDepsT],
        wrapped_tools: dict[str, ToolsetTool[AgentDepsT]],
        sanitized_to_original: dict[str, str],
        callable_defs: dict[str, ToolDefinition],
    ) -> None:
        """Record this step's dispatch ingredients; called by `CodeModeToolset.get_tools`.

        Eligibility is resolved here: allowlisted names, minus `sequential` tools, which
        execution runs alone at their call, an ordering that an early launch would break.
        """
        if self.allowlist == 'declared':
            eligible = frozenset(
                name
                for name, tool_def in callable_defs.items()
                if not tool_def.sequential and declares_speculation_safety(tool_def)
            )
        else:
            allowlist = self.allowlist
            eligible = frozenset(
                name
                for name, tool_def in callable_defs.items()
                if not tool_def.sequential and sanitized_to_original.get(name, name) in allowlist
            )
        self._step = _StepIngredients(
            wrapped=wrapped,
            wrapped_tools=wrapped_tools,
            sanitized_to_original=sanitized_to_original,
            eligible=eligible,
        )

    # -- streaming side ---------------------------------------------------------------------

    async def observe(self, event: AgentStreamEvent, ctx: RunContext[AgentDepsT]) -> None:
        """Feed one stream event; launches tasks for any newly speculatable calls."""
        if self._run_step != ctx.run_step:
            self._run_step = ctx.run_step
            self._tool_part_indexes.clear()
            await self._retire_stale(ctx)
        if isinstance(event, PartStartEvent) and not isinstance(event.part, ToolCallPart):
            self._tool_part_indexes.discard(event.index)
        if isinstance(event, PartStartEvent) and isinstance(event.part, ToolCallPart):
            preceded = bool(self._tool_part_indexes - {event.index})
            self._tool_part_indexes.add(event.index)
            if preceded:
                # Earlier calls may mutate the state this snippet reads. Prelaunch at normal
                # dispatch instead, after the tool manager has enforced execution ordering.
                self._index_to_part.pop(event.index, None)
                return
        match event:
            case PartStartEvent(part=ToolCallPart() as part) if part.tool_name == RUN_CODE_TOOL_NAME:
                await self._scan(self._open_watch(part, event.index, ctx.run_step), ctx)
            case PartStartEvent():
                self._index_to_part.pop(event.index, None)
            case PartDeltaEvent(delta=ToolCallPartDelta() as delta):
                watch = self._watch_at(event.index, delta.tool_call_id)
                if watch is not None:
                    self._extend_args(watch, delta)
                    await self._scan(watch, ctx)
            case PartEndEvent():
                watch = self._watch_at(event.index, None)
                if watch is not None:
                    # The arguments are complete: every statement is closed now, including the
                    # trailing ones the line-conservative scanner held back (streamed code rarely
                    # ends with a newline, so without this a snippet's last statements never
                    # launch and their dispatches go cold).
                    await self._scan(watch, ctx, final=True)
            case _:
                pass
        await self._emit_settles(ctx)

    def _open_watch(self, part: ToolCallPart, part_index: int, run_step: int) -> _PartWatch:
        """Start watching a streamed `run_code` part, seeded with the arguments it started with."""
        watch = _PartWatch(tool_call_id=part.tool_call_id, run_step=run_step)
        if isinstance(part.args, str):
            watch.args_text = part.args
        elif isinstance(part.args, dict):
            watch.args_dict = dict(part.args)
        self._parts[part.tool_call_id] = watch
        self._index_to_part[part_index] = part.tool_call_id
        return watch

    @staticmethod
    def _extend_args(watch: _PartWatch, delta: ToolCallPartDelta) -> None:
        if isinstance(delta.args_delta, str):
            watch.args_text += delta.args_delta
        elif isinstance(delta.args_delta, dict):
            watch.args_dict = {**(watch.args_dict or {}), **delta.args_delta}

    async def _retire_stale(self, ctx: RunContext[AgentDepsT]) -> None:
        """Evict launches no snippet can legitimately claim any more.

        A failed snippet keeps its launches for the retry, which is the next model step. By the
        step after that the retry has either claimed them or gone cold, so anything still queued
        is stale: adopting it later would hand an unrelated snippet a result from minutes ago.
        """
        for part_id, watch in list(self._parts.items()):
            if watch.run_step >= ctx.run_step - 1:
                continue
            del self._parts[part_id]
            await self._evict(replace(ctx, tool_call_id=part_id, tool_name=RUN_CODE_TOOL_NAME), watch)

    def _watch_at(self, part_index: int, tool_call_id: str | None) -> _PartWatch | None:
        """Route a delta by part index, following a call id the provider rewrites mid-stream.

        Without the re-key, the executed call would look up a part the stream never recorded
        under that id, and the launches would outlive the snippet instead of being evicted.
        """
        indexed_id = self._index_to_part.get(part_index)
        if indexed_id is None:
            return None
        watch = self._parts[indexed_id]
        if tool_call_id is not None and tool_call_id != indexed_id:
            del self._parts[indexed_id]
            self._parts[tool_call_id] = watch
            self._index_to_part[part_index] = tool_call_id
            watch.tool_call_id = tool_call_id
        return watch

    @property
    def _current_step(self) -> _StepIngredients[AgentDepsT]:
        step = self._step
        assert step is not None, '`get_tools` primes the step before the model streams or `run_code` dispatches'
        return step

    @staticmethod
    def _run_is_sequential(ctx: RunContext[AgentDepsT]) -> bool:
        """Whether the run opted every tool call into serial execution, which launches would break."""
        tool_manager = ctx.tool_manager
        return tool_manager is not None and global_mode_is_sequential(tool_manager.get_parallel_execution_mode)

    async def _scan(self, watch: _PartWatch, ctx: RunContext[AgentDepsT], *, final: bool = False) -> None:
        step = self._current_step
        if not step.eligible or watch.halted or self._run_is_sequential(ctx):
            return
        code = self._decode(watch)
        if code is None:
            return
        part_ctx = replace(ctx, tool_call_id=watch.tool_call_id, tool_name=RUN_CODE_TOOL_NAME)
        newlines = code.count('\n')
        if not final and newlines == watch.scanned_newlines:
            # No line boundary since the last scan: nothing can have closed. Report the grown
            # code for live rendering and skip the parse work.
            await part_ctx.emit(SpeculativeCodeUpdateEvent(code=code, closed_statement_count=watch.closed_count))
            return
        watch.scanned_newlines = newlines
        watch.closed_count = self._count_closed(code, final=final)
        await part_ctx.emit(SpeculativeCodeUpdateEvent(code=code, closed_statement_count=watch.closed_count))
        # Launch from the raw text, not the closed statements: a call is ready once its closing
        # paren has streamed, even while its enclosing statement (an `if` arm, a `with` body) is
        # still being generated. Rescans recount every occurrence in the grown prefix, so
        # `demanded` is reconciled to the count rather than incremented.
        extracted_calls, walked = _text_literal_calls(
            self._ordered_prefix(code), step.eligible, MAX_SCAN_WORK_CHARS - watch.scan_work_chars
        )
        if not self._charge_scan_work(watch, walked):
            return
        seen: dict[str, int] = {}
        for extracted in extracted_calls:
            key = _canonical_key(extracted.sandbox_name, extracted.kwargs)
            seen[key] = seen.get(key, 0) + 1
            if seen[key] <= watch.demanded.get(key, 0):
                continue
            if watch.launched >= self.launch_cap:
                return
            watch.demanded[key] = seen[key]
            if watch.demanded[key] <= self._in_flight(key):
                # Already covered, usually by a failed attempt's surviving launch; the snippet
                # claims it at execution. If another part claims it first, the execution
                # prefetch launches the deficit.
                continue
            await self._launch(part_ctx, watch, step, extracted, phase='streaming')

    def _decode(self, watch: _PartWatch) -> str | None:
        """The code streamed so far, or `None` when it is undecodable or over the scan budget."""
        if watch.args_dict is not None:
            code = watch.args_dict.get('code')
            if not isinstance(code, str):
                return None
        else:
            if len(watch.args_text) > MAX_SCAN_CHARS:
                watch.halted = True
                return None
            args = decode_partial_args(watch.args_text)
            if args is None:
                return None
            decoded = args.get('code')
            if not isinstance(decoded, str):
                return None
            code = decoded
        # Every scan rereads the whole prefix, so cumulative work is quadratic in snippet length
        # without this bound.
        return code if self._charge_scan_work(watch, len(code)) else None

    @staticmethod
    def _charge_scan_work(watch: _PartWatch, chars: int) -> bool:
        """Account host-side parsing against the part's budget; a part past it stays whole until dispatch."""
        if chars > MAX_SCAN_WORK_CHARS - watch.scan_work_chars:
            watch.halted = True
            return False
        watch.scan_work_chars += chars
        return True

    @staticmethod
    def _count_closed(code: str, *, final: bool) -> int:
        if not final:
            return len(closed_statements(code))
        try:
            return len(parse_code(code).body)
        except (SyntaxError, ValueError, RecursionError, MemoryError):
            return len(closed_statements(code))

    def _in_flight(self, key: str) -> int:
        return sum(
            call.unsafe_epoch == self._unsafe_epoch
            for watch in self._parts.values()
            for call in watch.calls.get(key, ())
        )

    async def _launch(
        self,
        ctx: RunContext[AgentDepsT],
        watch: _PartWatch,
        step: _StepIngredients[AgentDepsT],
        extracted: _ExtractedCall,
        *,
        phase: Literal['streaming', 'execution'],
    ) -> None:
        sandbox_name = extracted.sandbox_name
        original_name = step.sanitized_to_original.get(sandbox_name, sandbox_name)
        launch_id = f'{watch.tool_call_id}__spec_{watch.launched + 1}'
        parent_manager = ctx.tool_manager
        tool_manager = ToolManager(
            toolset=step.wrapped,
            root_capability=parent_manager.root_capability if parent_manager is not None else None,
            ctx=ctx,
            tools=step.wrapped_tools,
        )
        args = schema_arg_names(step.wrapped_tools[original_name].tool_def, extracted.kwargs)
        call_part = ToolCallPart(tool_name=original_name, args=args, tool_call_id=launch_id)
        call = SpeculativeCall(
            sandbox_name=sandbox_name,
            original_name=original_name,
            kwargs=extracted.kwargs,
            launch_id=launch_id,
            started_at=time.perf_counter(),
            unsafe_epoch=self._unsafe_epoch,
        )

        async def settle() -> None:
            # An error settles on the call, as for a cold call: the registry would otherwise end the
            # run over a launch nobody may claim. A cancellation still propagates, so the handle settles
            # as cancelled.
            try:
                # Nothing launched while the model streams runs before a parallel input guard allowed the prompt,
                # as eager execution feeds no statement before then.
                if not await input_guardrails_allow(ctx):
                    call.outcome = NestedCallOutcome(
                        error=RuntimeError(
                            f'Tool {original_name!r} did not run: an input guardrail did not allow the prompt.'
                        ),
                        tool_kind=step.wrapped_tools[original_name].tool_def.tool_kind,
                    )
                    return
                call.outcome = await run_nested_call(tool_manager, call_part)
            except (asyncio.CancelledError, KeyboardInterrupt, SystemExit, GeneratorExit):
                raise
            except BaseException as exc:
                # Native panics are `BaseException`s; the claiming dispatch raises them as a cold call would. Process
                # signals and cancellation are not failures of the call, so they propagate instead of waiting for a claim.
                call.panic = exc
            finally:
                call.settled_at = time.perf_counter()

        try:
            # `cancel`: a launch nobody claimed is worthless once the run is over, and the registry
            # cancels it then, including when the run itself is cancelled. Durable engines that can't
            # track work alongside the run raise here, as does a registry whose run has ended, and the
            # launch is skipped: speculation is an optimization, so the snippet's own dispatch runs cold.
            call.work = ctx.in_flight.start(
                lambda: self._run_bounded(settle),
                kind='speculative_tool_call',
                name=original_name,
                id=launch_id,
                on_end='cancel',
            )
        # Speculation is off under every durable engine, and a run's stream events arrive before its registry
        # closes, so no run reaches this.
        except UserError:  # pragma: no cover
            return
        watch.launched += 1
        self.stats.launched += 1
        watch.calls.setdefault(_canonical_key(sandbox_name, extracted.kwargs), deque()).append(call)
        await ctx.emit(
            SpeculativeCallLaunchedEvent(
                launch_id=launch_id,
                sandbox_function_name=sandbox_name,
                wrapped_tool_name=original_name,
                arguments=extracted.kwargs,
                line_start=extracted.line_start,
                line_end=extracted.line_end,
                phase=phase,
            )
        )

    async def _run_bounded(self, settle: Callable[[], Coroutine[Any, Any, None]]) -> None:
        """Run a launch so that cancelling it waits for it to stop only within `CANCEL_TIMEOUT_SECONDS`.

        The registry waits for cancelled work without a deadline, and a tool that swallows the
        cancellation, or a plain `def` tool whose worker thread can't be interrupted, would then hold
        run teardown until it returns. The launch therefore runs as an inner task that is abandoned
        once the budget is spent, and kept in `_abandoned` until it finishes.
        """
        launch = asyncio.create_task(settle())
        try:
            # Not `await launch`: that would forward our cancellation and then wait for it without a deadline.
            await asyncio.wait({launch})
        except asyncio.CancelledError:
            launch.cancel()
            stopped, _ = await asyncio.wait({launch}, timeout=CANCEL_TIMEOUT_SECONDS)
            if not stopped:
                self._abandoned.add(launch)
                launch.add_done_callback(self._abandoned.discard)
            raise
        launch.result()

    async def _emit_settles(self, ctx: RunContext[AgentDepsT]) -> None:
        """Report launches that finished since the watcher last saw stream traffic."""
        for watch in self._parts.values():
            for queue in watch.calls.values():
                for call in queue:
                    if call.settle_emitted or not call.done():
                        continue
                    call.settle_emitted = True
                    await replace(ctx, tool_call_id=watch.tool_call_id, tool_name=RUN_CODE_TOOL_NAME).emit(
                        SpeculativeCallSettledEvent(
                            launch_id=call.launch_id,
                            outcome='failed' if call.settled_state() == 'failed' else 'ready',
                            elapsed_ms=call.elapsed_ms(),
                        )
                    )

    # -- execution side ---------------------------------------------------------------------

    def _ordered_prefix(self, code: str) -> str:
        """Do not speculate beyond a tool whose effects are not declared safe."""
        step = self._current_step
        names = set(step.wrapped_tools) | step.sanitized_to_original.keys()
        for name in names - step.eligible:
            match = re.search(rf'\b{re.escape(name)}\s*\(', code)
            if match is not None:
                code = code[: match.start()]
        return code

    async def prelaunch_for_execution(
        self, ctx: RunContext[AgentDepsT], execution: RunCodeExecution, code: str
    ) -> None:
        """Launch every literal eligible call the snippet holds, before the sandbox takes a step.

        Sequential `await`s execute one statement at a time, so a cold eligible call blocks every
        statement after it. At execution start the code is complete: launching the calls the
        stream watcher never saw (single-chunk argument deltas, provider quirks) means the
        snippet's awaits collect from tasks that are all already running, and wall time
        approaches the longest call instead of the sum. Only the deficit against launches already
        in flight is started, so FIFO multiplicity stays exact.
        """
        step = self._current_step
        if not step.eligible or self._run_is_sequential(ctx) or len(code) > MAX_SCAN_CHARS:
            # Oversized snippets skip host-side parsing entirely, like the stream scan: the
            # sandbox parser applies its own resource limits at dispatch.
            return
        try:
            body = parse_code(self._ordered_prefix(code)).body
        except (SyntaxError, ValueError, RecursionError, MemoryError):
            return
        extracted_calls = _literal_calls(body, step.eligible)
        if not extracted_calls:
            return
        watch = self._watch_for(ctx, execution)
        demanded: dict[str, int] = {}
        for extracted in extracted_calls:
            key = _canonical_key(extracted.sandbox_name, extracted.kwargs)
            demanded[key] = demanded.get(key, 0) + 1
            if demanded[key] <= self._in_flight(key):
                continue
            if watch.launched >= self.launch_cap:
                return
            await self._launch(ctx, watch, step, extracted, phase='execution')

    def _watch_for(self, ctx: RunContext[AgentDepsT], execution: RunCodeExecution) -> _PartWatch:
        """The watch for an executing part, created when the stream never showed the part."""
        parent_id = execution.parent_tool_call_id
        return self._parts.setdefault(parent_id, _PartWatch(tool_call_id=parent_id, run_step=ctx.run_step))

    def eligible(self, sandbox_name: str) -> bool:
        """Whether this sandbox function may speculate this step; drives miss reporting."""
        return sandbox_name in self._current_step.eligible

    def claim(self, parent_tool_call_id: str, sandbox_name: str, kwargs: dict[str, object]) -> SpeculativeCall | None:
        """Pop the oldest usable launch matching this dispatch, if any.

        Prefers the watch recorded under this part's id, then falls back to any other watch
        holding an exact `(function, arguments)` match: some providers re-key a tool call between
        the streamed part and its executed form, which would otherwise turn every launch into a
        miss, and the purity promise makes an identical launch from another part interchangeable.
        Launches that predate a call to a tool that is not eligible stay queued for eviction.

        A launch `tool_calls_limit` refused is not usable: other launches may still have been
        pending when it was checked. It stays unclaimed, so eviction reports it, and without a
        usable launch the dispatch runs cold against the count as it is now.
        """
        key = _canonical_key(sandbox_name, kwargs)
        primary = self._parts.get(parent_tool_call_id)
        watches = [primary] if primary is not None else []
        watches.extend(watch for part_id, watch in self._parts.items() if part_id != parent_tool_call_id)
        for watch in watches:
            queue = watch.calls.get(key, deque[SpeculativeCall]())
            for call in queue:
                if call.unsafe_epoch != self._unsafe_epoch:
                    continue
                # Consume exceptional launches before adoption raises, so a retry can run cold.
                if call.outcome is not None and isinstance(call.outcome.run_ending_error, UsageLimitExceeded):
                    continue
                queue.remove(call)
                return call
        return None

    async def adopt(
        self,
        ctx: RunContext[AgentDepsT],
        execution: RunCodeExecution,
        claimed: SpeculativeCall,
        call_part: ToolCallPart,
    ) -> Any:
        """Resolve a dispatch from a call launched while the snippet was still streaming.

        Budget accounting already happened at dispatch, exactly as for a cold call. The launch ran
        under a provisional tool call id, so the history parts are recorded here under the real
        nested id instead.
        """
        execution.nested_calls[call_part.tool_call_id] = call_part
        ready_at_claim = claimed.done()
        try:
            await claimed.work.result()
        except asyncio.CancelledError:
            # The dispatch was cancelled, e.g. by a snippet that raised before awaiting it: stop the launch as a
            # cold call would be stopped, and wait for it to stop. The claim took it off every queue, so nothing
            # else would. The wait is bounded: a launch gives up on its tool after `CANCEL_TIMEOUT_SECONDS`.
            claimed.work.cancel()
            await claimed.work.wait()
            raise
        self.stats.adopted += 1
        watch = self._watch_for(ctx, execution)
        watch.hits += 1
        watch.hidden_ms += claimed.elapsed_ms()
        await ctx.emit(
            SpeculativeCallClaimedEvent(
                launch_id=claimed.launch_id,
                nested_tool_call_id=call_part.tool_call_id,
                wrapped_tool_name=claimed.original_name,
                ready_at_claim=ready_at_claim,
                elapsed_ms=claimed.elapsed_ms(),
            )
        )
        if claimed.panic is not None:
            raise claimed.panic
        assert claimed.outcome is not None, 'a launch that finished without a panic has its outcome'
        return execution.finish(call_part, claimed.outcome)

    async def report_miss(
        self,
        ctx: RunContext[AgentDepsT],
        execution: RunCodeExecution,
        sandbox_name: str,
        call_part: ToolCallPart,
    ) -> None:
        """Record a speculation-eligible dispatch that found no launch and runs cold."""
        self._watch_for(ctx, execution).misses += 1
        await ctx.emit(
            SpeculativeCallMissedEvent(
                sandbox_function_name=sandbox_name,
                wrapped_tool_name=call_part.tool_name,
                nested_tool_call_id=call_part.tool_call_id,
            )
        )

    async def evict_part(self, ctx: RunContext[AgentDepsT], parent_tool_call_id: str) -> dict[str, object] | None:
        """Drop unclaimed launches for one `run_code` part that ran to completion, and summarize it.

        Whatever was not claimed (wrong-branch conditionals, rewritten lines) is garbage for this
        part. Failed snippets keep their launches: syntax and type errors fail before any
        dispatch, and the retry claims the survivors under its fresh tool call id.
        """
        watch = self._parts.pop(parent_tool_call_id, None)
        if watch is None:
            return None
        evicted = await self._evict(ctx, watch)
        if not watch.hits and not watch.misses and not evicted:
            return None
        return {
            'hits': watch.hits,
            'hidden_ms': round(watch.hidden_ms, 3),
            'misses': watch.misses,
            'wasted': len(evicted),
        }

    async def aclose(self) -> None:
        """Run-end cleanup: forget every launch no snippet ever claimed.

        The launches themselves are cancelled by the run's in-flight registry (`on_end='cancel'`),
        which does it inside a shielded scope, so a run cancelled through an anyio scope still
        stops them. Each launch waits at most `CANCEL_TIMEOUT_SECONDS` for its tool to stop, so a
        tool that ignores the cancellation can't hold the run's end. This only drops the bookkeeping
        and counts them as evicted.
        """
        parts, self._parts = self._parts, {}
        self._index_to_part.clear()
        for watch in parts.values():
            self.stats.evicted += sum(len(queue) for queue in watch.calls.values())

    async def close(self) -> None:
        """Deprecated: renamed to `aclose`."""
        warn_callable_renamed('SpeculationCoordinator.close', 'SpeculationCoordinator.aclose')
        await self.aclose()

    async def _evict(
        self, ctx: RunContext[AgentDepsT], watch: _PartWatch
    ) -> list[tuple[SpeculativeCall, Literal['pending', 'ready', 'failed']]]:
        """Cancel a watch's unclaimed launches and report each one."""
        evicted = await self._cancel_watch(watch)
        for call, state in evicted:
            await ctx.emit(
                SpeculativeCallEvictedEvent(
                    launch_id=call.launch_id,
                    wrapped_tool_name=call.original_name,
                    state=state,
                )
            )
        return evicted

    async def _cancel_watch(
        self, watch: _PartWatch
    ) -> list[tuple[SpeculativeCall, Literal['pending', 'ready', 'failed']]]:
        evicted: list[tuple[SpeculativeCall, Literal['pending', 'ready', 'failed']]] = []
        for queue in watch.calls.values():
            for call in queue:
                # Capture where the launch stood before cancellation rewrites it.
                evicted.append((call, call.settled_state()))
                call.work.cancel()
                self.stats.evicted += 1
        watch.calls.clear()
        # Wait for the cancellations to unwind before the run moves on. Each launch waits for its tool
        # only within `CANCEL_TIMEOUT_SECONDS`, so a tool that swallows the cancellation can't hold the
        # `run_code` result hostage. Abandoning such a tool is safe, it starts no further tool calls.
        for call, _ in evicted:
            await call.work.wait()
        return evicted
