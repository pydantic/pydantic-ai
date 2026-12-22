"""Let the model ask you multiple-choice questions inline, without leaving the transcript.

The built-in `ask_user` plugin: inline questions that keep the transcript visible.
"""

from collections.abc import Callable, Sequence
from contextlib import nullcontext
from functools import partial

import anyio
from pydantic import BaseModel, ConfigDict, Field, ValidationError
from rich.console import Console, RenderableType
from rich.text import Text

from pydantic_ai import AgentStreamEvent, FunctionToolCallEvent
from pydantic_ai.capabilities import AgentCapability
from pydantic_ai_harness.ask_user import (
    TOOL_NAME,
    AskUser,
    AskUserAnswer,
    AskUserAnsweredEvent,
    AskUserRequest,
    AskUserResponse,
)
from pydantic_ai_harness.permissions import Approver, PermissionDecision, PermissionRequest
from pydantic_ai_harness.plan_mode import PlanApprovalDecision, PlanApprovalRequest, PlanApprover
from pydantic_ai_harness.sub_agents import DelegationTasks
from pydantic_ai_pax.plugins import ComposerAnswerer, FullScreen, Plugin
from pydantic_ai_pax.plugins.process_plugins import handled_session
from pydantic_ai_pax.runtime.permissions import (
    PLAN_APPROVAL_WAIT,
    TOOL_APPROVAL_WAIT,
    approval_handler,
    approval_question,
    decision,
    shown_in_full,
    wait_for_approval,
)
from pydantic_ai_pax.runtime.plan_mode import (
    plan_approval_decision,
    plan_approval_question,
    plan_summary_shown_in_full,
)
from pydantic_ai_pax.ui.menus.menu_worker import run_worker
from pydantic_ai_pax.ui.menus.question_menu import QuestionMenu
from pydantic_ai_pax.ui.prompt.question_input import QuestionKey, question_input
from pydantic_ai_pax.ui.prompt.screen import picker_scope
from pydantic_ai_pax.ui.prompt.terminal import is_hidden
from pydantic_ai_pax.ui.rendering import theme
from pydantic_ai_pax.ui.rendering.rendering import prompt_line
from pydantic_ai_pax.ui.rendering.tool_output import terminal_text, tool_header


class TerminalAnswerer:
    """Serialize inline question requests while the shell's input reader is suspended."""

    def __init__(
        self,
        *,
        full_screen: FullScreen,
        console: Console | None = None,
        runner: Callable[[QuestionMenu], tuple[str, ...] | str | None] | None = None,
        composer: ComposerAnswerer | None = None,
    ) -> None:
        """Use the shell handoff for exclusive input ownership, not an alternate screen.

        With `composer`, usually `host.ask_in_composer`, a request goes to the session's composer instead, and to
        the picker only when no composer serves the session. When `composer` is set and `console` is a Pax session
        console (`host.console`), it resolves to the asking session's console across focus switches; any other
        explicit `Console` is kept as given.
        """
        self._full_screen = full_screen
        self._console = console if console is not None else Console()
        self._runner = runner
        self._composer = composer
        self._terminal = anyio.Lock(fast_acquire=True)

    def _session_hidden(self) -> bool:
        if (session := handled_session()) is not None:
            return is_hidden(session.host.console)
        return is_hidden(self._console)

    def _resolve_console(self) -> Console:
        if (
            self._composer is not None
            and (session := handled_session()) is not None
            and (is_hidden(self._console) or session.is_session_console(self._console))
        ):
            return session.host.console
        return self._console

    async def __call__(self, request: AskUserRequest, /) -> AskUserResponse:
        """Answer every question or decline the entire request."""
        return await self._answer(request, approval=False)

    async def ask_approval(self, request: PermissionRequest) -> AskUserResponse:
        """Ask `approval_question` about a held call, first printing what it runs in full.

        The picker cuts its question to the rows the terminal leaves it, which a resize can shrink while
        it is open, so a command is always printed in full, and a path when the question cuts it.
        """
        held = (
            None
            if request.action == 'write' and shown_in_full(request)
            else Text(f'{terminal_text(request.call.tool_name)} waits for approval to run:\n')
        )
        if held is not None:
            held.append(terminal_text(request.subject, keep='\t\n'))
        return await self._answer(approval_question(request), approval=True, held=held)

    async def ask_plan_approval(self, request: PlanApprovalRequest) -> AskUserResponse:
        """Ask `plan_approval_question`, first printing a long plan summary in full."""
        held = None if plan_summary_shown_in_full(request) else Text('Proposed plan:\n')
        if held is not None:
            held.append(terminal_text(request.summary, keep='\t\n'))
        return await self._answer(plan_approval_question(request), approval=True, held=held)

    async def _answer(self, request: AskUserRequest, *, approval: bool, held: Text | None = None) -> AskUserResponse:
        while True:
            if self._runner is None and self._composer is not None:
                response = await self._composer(request, approval=approval, preamble=held)
                if response is not None:
                    return response
                if self._session_hidden():
                    # Line-mode and headless sessions never open a picker (`is_terminal` is False); park so a racing browser can answer.
                    await anyio.sleep_forever()
            if (response := await self._ask(request, held=held)) is not None:
                return response

    async def _ask(self, request: AskUserRequest, *, held: Text | None = None) -> AskUserResponse | None:
        async with self._terminal, self._full_screen():
            if self._runner is None and self._composer is not None and self._session_hidden():
                return None
            console = self._resolve_console()
            with picker_scope() as scope:
                if scope.cancel_called:
                    return None
                child_id = DelegationTasks.child_id()
                asker = None if child_id is None else f'Task [{child_id[:8]}]'
                if asker is not None:
                    console.print(f'{asker} requests your input', markup=False)
                if held is not None:
                    console.print(held)
                with question_input() if self._runner is None else nullcontext(None) as key_source:
                    return await self.answer_questions(
                        request=request, key_source=key_source, asker=asker, console=console
                    )
        return None

    async def answer_questions(
        self,
        *,
        request: AskUserRequest,
        key_source: Callable[[], QuestionKey] | None,
        asker: str | None = None,
        console: Console | None = None,
    ) -> AskUserResponse:
        """Keep one decoder for the batch so pasted text cannot escape to the next question."""
        target = self._resolve_console() if console is None else console
        answers: list[AskUserAnswer] = []
        for position, question in enumerate(request.questions, start=1):
            menu = QuestionMenu(question=question, position=position, total=len(request.questions), asker=asker)
            if self._runner is not None:
                operation = partial(self._runner, menu)
            else:
                assert key_source is not None
                operation = partial(menu.run, console=target, key_source=key_source)
            selected = await run_worker(operation, inline=True)
            if selected is None:
                return AskUserResponse(cancelled=True)
            answers.append(
                AskUserAnswer(header=question.header, custom_answer=selected)
                if isinstance(selected, str)
                else AskUserAnswer(header=question.header, selected=selected)
            )
        return AskUserResponse(answers=tuple(answers))


class _Header(BaseModel):
    header: str


class _Headers(BaseModel):
    """Only the display fields of the call; the harness validates the rest."""

    questions: list[_Header]


def render_call(event: FunctionToolCallEvent) -> RenderableType:
    """Name the questions, not their raw JSON: the picker shows each one in full right after."""
    try:
        headers = _Headers.model_validate_json(event.part.args_as_json_str()).questions
    except ValidationError:
        headers = []
    return tool_header(name=TOOL_NAME, argument=', '.join(question.header for question in headers))


def render_answer(event: AskUserAnsweredEvent) -> RenderableType:
    """Leave a record of what was picked in the transcript, since the menu itself is gone."""
    text = Text()
    if event.failed:
        text.append('● The question failed', style=theme.color(theme.MUTED))
        return text
    if event.timed_out:
        text.append('● Nobody answered in time; the model chooses for itself', style=theme.color(theme.MUTED))
        return text
    if event.response.cancelled:
        text.append('● You declined to answer', style=theme.color(theme.MUTED))
        return text
    for index, answer in enumerate(event.response.answers):
        if index:
            text.append('\n')
        text.append('● ', style=theme.color(theme.MUTED))
        text.append(answer.header, style=theme.color(theme.ACCENT))
        if answer.custom_answer is not None:
            # A typed answer is the user's own words, so it reads like a prompt they typed, not muted output.
            text.append(':\n', style=theme.color(theme.MUTED))
            text.append_text(prompt_line(answer.custom_answer))
        else:
            text.append(f': {", ".join(answer.selected)}', style=theme.color(theme.MUTED))
    return text


def render_question(event: AgentStreamEvent) -> RenderableType | None:
    """The transcript's lines for an `ask_user_question` call and its answer; `None` for other events."""
    if isinstance(event, FunctionToolCallEvent) and event.part.tool_name == TOOL_NAME:
        return render_call(event)
    return render_answer(event) if isinstance(event, AskUserAnsweredEvent) else None


def terminal_approver(answerer: TerminalAnswerer) -> Approver:
    """Ask about each call `Permissions` holds in the terminal's picker."""

    async def approve(request: PermissionRequest) -> PermissionDecision:
        with wait_for_approval(TOOL_APPROVAL_WAIT):
            return decision(await answerer.ask_approval(request))

    return approve


def terminal_plan_approver(answerer: TerminalAnswerer) -> PlanApprover:
    """Ask about each `exit_plan_mode` call `PlanMode` holds in the terminal's picker or composer."""

    async def approve(request: PlanApprovalRequest) -> PlanApprovalDecision:
        with wait_for_approval(PLAN_APPROVAL_WAIT):
            return plan_approval_decision(await answerer.ask_plan_approval(request))

    return approve


UNATTENDED_FEATURE = 'ask-user-unattended'
"""Builds without it would reject a saved `questions` or `question_timeout_seconds`, so they drop them instead."""


class AskUserSettings(BaseModel):
    """Whether the terminal picker offers the model questions, and how long each one waits for you."""

    model_config = ConfigDict(extra='forbid', frozen=True, strict=True, use_attribute_docstrings=True)

    questions: bool = True
    """Offer the model `ask_user_question`. Turn off in a session nobody watches; approvals still ask you."""
    question_timeout_seconds: float | None = Field(default=None, gt=0)
    """Seconds each `ask_user_question` call waits before the model is told nobody answered. Empty waits for you.

    Approvals always wait: a question timing out never approves anything.
    """


class AskUserPlugin(Plugin[AskUserSettings]):
    """`AskUser` and `/permissions` / `/plan` approvals with the terminal answerer, a readable call header, and answer lines."""

    requires = {
        'questions': [UNATTENDED_FEATURE],
        'question_timeout_seconds': [UNATTENDED_FEATURE],
    }

    def get_capabilities(self) -> Sequence[AgentCapability[None]]:
        # The picker needs a terminal; a session without one, such as one the browser runs, gets no question tool.
        if not self.host.console.is_terminal:
            return ()
        answerer = TerminalAnswerer(
            full_screen=self.host.full_screen, console=self.host.console, composer=self.host.ask_in_composer
        )
        approvals = approval_handler(terminal_approver(answerer), approve_plan=terminal_plan_approver(answerer))
        if not self.settings.questions:
            return (approvals,)
        return (AskUser(answerer=answerer, timeout=self.settings.question_timeout_seconds), approvals)

    def render(self, event: AgentStreamEvent) -> RenderableType | None:
        return render_question(event)
