"""Session plan mode: `/plan`, `Shift+Tab`, status indicator, plan panel wiring, and approval questions.

Harness `PlanMode` filters mutating built-in tools, bundles `Planning`, and exposes `exit_plan_mode`. This module
tracks the per-session toggle (off by default, reset on conversation switch), binds `PlanMode` only once
activated in a conversation so turning it off stays cache-prefix-stable, and translates `PlanApprovalRequest`
into an `ask_user` question shared by the terminal picker, composer, and web UI.

Plan mode is on while the bound `PlanMode`'s guard is loaded. `PlanMode` follows the toggle by loading and unloading
the guard as each run starts and before each model request, so a toggle mid-turn reaches the next model request. The
calls of a response the model was already answering when the user switched plan mode on run with permissions at
`read-only` instead (see `pending_on`).
"""

from collections.abc import Callable, Generator, Sequence
from contextlib import contextmanager
from pathlib import Path
from typing import Generic, TypeVar

from rich.console import RenderableType

from pydantic_ai import AgentStreamEvent, RunContext
from pydantic_ai.capabilities import AgentCapability
from pydantic_ai_harness._capability_tree import capabilities_of_type
from pydantic_ai_harness.ask_user import AskUserRequest, AskUserResponse, Question, QuestionOption
from pydantic_ai_harness.plan_mode import PlanApprovalDecision, PlanApprovalRequest, PlanMode, plan_mode_guards
from pydantic_ai_harness.plan_mode._capability import plan_mode_started
from pydantic_ai_harness.planning import InMemoryPlanStore, Planning, PlanStore, SqlitePlanStore
from pydantic_ai_pax.builtin_plugins.planning import PlanPanels, clear_plan
from pydantic_ai_pax.runtime.permissions import is_capability, printable

DepsT = TypeVar('DepsT')

USAGE = 'Usage: /plan [on|off|status]'
SUBCOMMANDS = ('on', 'off', 'status')

HEADER = 'Approve plan?'
PROMPT = 'Approve this plan to leave plan mode and begin implementing it.'
APPROVE = 'Approve and start implementing'
REVISE = 'Keep planning'
EXTERNALLY_MANAGED = 'This agent manages plan mode itself; /plan cannot override it.'
_QUESTION_LENGTH = 500
"""What an `ask_user` question may hold; a longer plan summary is printed in full before the picker."""


def plan_approval_question(request: PlanApprovalRequest) -> AskUserRequest:
    """`request` as a question: approve to start implementing, or keep planning (a typed answer sends feedback)."""
    text = _question_text(request)
    if len(text) > _QUESTION_LENGTH:
        text = text[: _QUESTION_LENGTH - 1] + '…'
    return AskUserRequest(
        id=request.call.tool_call_id,
        questions=(
            Question(
                header=HEADER,
                question=text,
                options=(
                    QuestionOption(
                        label=APPROVE,
                        description='Leave plan mode and continue under normal permissions.',
                    ),
                    QuestionOption(
                        label=REVISE,
                        description='Stay in plan mode. Type feedback instead to revise the plan.',
                    ),
                ),
            ),
        ),
    )


def plan_summary_shown_in_full(request: PlanApprovalRequest) -> bool:
    """Whether `plan_approval_question` shows all of `request.summary`, rather than cutting it."""
    return len(_question_text(request)) <= _QUESTION_LENGTH


def _question_text(request: PlanApprovalRequest) -> str:
    if request.summary:
        return printable(f'{PROMPT}\n\n{request.summary}')
    return PROMPT


def plan_approval_decision(response: AskUserResponse) -> PlanApprovalDecision:
    """What the user decided: declining keeps planning, and a typed answer stays in plan mode with that feedback."""
    answer = response.answers[0] if response.answers and not response.cancelled else None
    if answer is None:
        return PlanApprovalDecision(approved=False)
    if answer.custom_answer is not None:
        return PlanApprovalDecision(approved=False, feedback=answer.custom_answer)
    picked = answer.selected[0] if answer.selected else REVISE
    return PlanApprovalDecision(approved=picked == APPROVE)


def has_plan_mode_guard(capabilities: Sequence[AgentCapability[DepsT]]) -> bool:
    """Whether `capabilities` already binds harness `PlanMode` (e.g. via `pax --agent`).

    A `PlanModeGuard` bound on its own doesn't count: nothing loads it as a run starts, so it enforces nothing.
    """
    guards = plan_mode_guards([capability for capability in capabilities if is_capability(capability)])
    return any(plan_mode_started(guard) for guard in guards)


def has_planning_capability(capabilities: Sequence[AgentCapability[DepsT]]) -> bool:
    """Whether `capabilities` already binds harness `Planning`."""
    return bool(capabilities_of_type((cap for cap in capabilities if is_capability(cap)), Planning))


def has_plan_panels(capabilities: Sequence[AgentCapability[DepsT]]) -> bool:
    """Whether `capabilities` already binds `PlanPanels` (from the `planning` built-in plugin)."""
    return bool(capabilities_of_type((cap for cap in capabilities if is_capability(cap)), PlanPanels))


class SessionPlanMode(Generic[DepsT]):
    """Per-session plan-mode toggle and cached `PlanMode` capability binding, off by default."""

    def __init__(
        self,
        *,
        conversation_id: Callable[[], str],
        database: Path | None = None,
        on_change: Callable[[], None] = lambda: None,
        managed_externally: Callable[[], bool] = lambda: False,
    ) -> None:
        self._conversation_id = conversation_id
        self._database = database
        self._on_change = on_change
        self._managed_externally = managed_externally
        self.active = False
        self._used_in: str | None = None
        self._in_turn = False
        self._bound_for_turn = False
        self._switched_on_in_turn = False
        self._memory_stores: dict[str, InMemoryPlanStore] = {}
        self._panels = PlanPanels[DepsT](fallback_conversation=conversation_id, database=database)
        self._planning = Planning[DepsT](store_resolver=self._store)
        self._with_planning = PlanMode[DepsT](
            active=lambda _ctx: self.active,
            planning=self._planning,
            on_approve=self._on_approve,
        )
        self._without_planning = PlanMode[DepsT](
            active=lambda _ctx: self.active,
            planning=False,
            on_approve=self._on_approve,
        )

    @property
    def pending_on(self) -> bool:
        """Whether plan mode was switched on mid-turn, so the rest of the turn runs with permissions at `read-only`.

        Without `PlanMode` bound for the turn, nothing loads plan mode until the next prompt. With it bound, plan mode
        loads on the next model request, which leaves the calls of the response the model is answering unguarded.
        """
        return self._in_turn and self.active and (not self._bound_for_turn or self._switched_on_in_turn)

    @property
    def bound_for_conversation(self) -> bool:
        """Whether `PlanMode` should be bound for the current conversation."""
        return self.active or self._used_in == self._conversation_id()

    def set_active(self, enabled: bool) -> str:
        """Turn plan mode on or off for this session and return the notice to show the user."""
        if self._managed_externally():
            return EXTERNALLY_MANAGED
        self.active = enabled
        if enabled:
            self._used_in = self._conversation_id()
            self._switched_on_in_turn = self._in_turn
        self._on_change()
        if enabled and self.pending_on and self._bound_for_turn:
            return 'Plan mode on: writes and commands ask first until full plan mode starts on the next model request.'
        if enabled and self.pending_on:
            return (
                'Plan mode on: writes and commands ask first for this turn; full plan mode starts on the next prompt.'
            )
        if enabled:
            return 'Plan mode on: read-only tools and planning until you approve the plan.'
        return 'Plan mode off: normal permissions apply.'

    def toggle(self) -> str:
        """Flip plan mode on or off, for `/plan` and `Shift+Tab`."""
        return self.set_active(not self.active)

    def status_text(self) -> str:
        """Describe whether plan mode is on or off."""
        if self._managed_externally():
            return EXTERNALLY_MANAGED
        if self.active:
            return 'Plan mode is on (read-only tools and planning). Use /plan off or Shift+Tab to exit.'
        return 'Plan mode is off. Use /plan on or Shift+Tab to enter.'

    def command(self, args: list[str]) -> str:
        """Handle `/plan [on|off|status]`; bare `/plan` toggles."""
        if not args:
            return self.toggle()
        if args == ['on']:
            return self.set_active(True)
        if args == ['off']:
            return self.set_active(False)
        if args == ['status']:
            return self.status_text()
        raise ValueError(USAGE)

    def reset(self) -> None:
        """Leave plan mode when the session switches to another conversation."""
        self.active = False
        self._used_in = None
        self._on_change()

    def capabilities(
        self, *, has_plan_mode: bool = False, has_planning: bool, has_panels: bool
    ) -> tuple[AgentCapability[DepsT], ...]:
        """Capabilities to bind on the next run; empty until plan mode is activated in this conversation."""
        if has_plan_mode or not self.bound_for_conversation:
            return ()
        plan_mode = self._without_planning if has_planning else self._with_planning
        return (plan_mode,) if has_panels else (plan_mode, self._panels)

    @contextmanager
    def turn(self, *, bound: bool) -> Generator[None]:
        """Track whether the running turn already has `PlanMode` bound."""
        self._in_turn = True
        self._bound_for_turn = bound
        self._switched_on_in_turn = False
        try:
            yield
        finally:
            self._in_turn = False
            self._bound_for_turn = False
            self._switched_on_in_turn = False

    def render(self, event: AgentStreamEvent) -> RenderableType | None:
        """Render the updated plan panel after plan-changing tool calls when `planning` plugin is not loaded."""
        return self._panels.render(event)

    async def clear_conversation(self, conversation_id: str) -> None:
        """Forget any saved or in-memory plan when a conversation is deleted."""
        self._memory_stores.pop(conversation_id, None)
        await clear_plan(self._database, conversation_id)

    def _on_approve(self, ctx: RunContext[DepsT]) -> None:
        del ctx
        self.active = False
        self._on_change()

    def _store(self, ctx: RunContext[DepsT]) -> PlanStore:
        """The plan of the shown conversation (in `plan.db` when saved, else in memory); other runs use fresh memory."""
        conversation_id = self._conversation_id()
        if ctx.conversation_id != conversation_id:
            return InMemoryPlanStore()
        if self._database is None:
            store: PlanStore = self._memory_stores.setdefault(conversation_id, InMemoryPlanStore())
        else:
            store = SqlitePlanStore(str(self._database), session=conversation_id)
        self._panels.track(ctx.run_id, store)
        return store
