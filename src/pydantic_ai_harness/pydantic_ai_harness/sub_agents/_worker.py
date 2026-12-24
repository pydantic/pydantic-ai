"""The worker side of a remote task: runs the sub-agent and talks to the delegating run over a transport."""

from __future__ import annotations

import logging
from collections.abc import Mapping
from dataclasses import dataclass, field
from datetime import UTC, datetime
from typing import Any, Generic

import anyio
import anyio.abc
from opentelemetry import context as otel_context, propagate

from pydantic_ai import AgentStreamEvent, CancellationToken, RunContext
from pydantic_ai.agent import AbstractAgent
from pydantic_ai.capabilities import WrapRunHandler
from pydantic_ai.exceptions import RunCancelled, RunTimedOut, UsageLimitExceeded, UserError
from pydantic_ai.messages import ModelMessage
from pydantic_ai.tools import AgentDepsT
from pydantic_ai.usage import RunUsage
from pydantic_ai_harness._report_delivery import enqueue_while_open
from pydantic_ai_harness._sub_agent_output import (
    ServingModelRecorder,
    cancel_pending_output,
    resumable_output_reason,
    unresumable_output_message,
)
from pydantic_ai_harness.sub_agents._control import TaskLink, task_group, validate_agent_name
from pydantic_ai_harness.sub_agents._events import (
    TaskAnsweredEvent,
    TaskCancelledEvent,
    TaskCancelRequestedEvent,
    TaskCompletedEvent,
    TaskFailedEvent,
    TaskForceCancelRequestedEvent,
    TaskProgressEvent,
    TaskQuestionAskedEvent,
    TaskRequestEvent,
    TaskResumedEvent,
    TaskRetriedEvent,
    TaskSettledEvent,
    TaskStartedEvent,
    TaskSteeredEvent,
    agent_mailbox,
    task_mailbox,
)
from pydantic_ai_harness.sub_agents._parent_message import DelegatedTask, task_message
from pydantic_ai_harness.sub_agents._tasks import CANCELLED_ANSWER
from pydantic_ai_harness.sub_agents._toolset import delegation_level
from pydantic_ai_harness.sub_agents._transport import SubAgentTransport

_STOP_REPORT_SECONDS = 5.0
"""How long a stopping worker tries to report each task it was running."""

_logger = logging.getLogger(__name__)


class _WorkerLink(TaskLink):
    """Joins a served sub-agent's run to its delegating run, over the transport."""

    def __init__(self, *, start: TaskRequestEvent, transport: SubAgentTransport) -> None:
        super().__init__(can_ask=start.can_ask_questions)
        self.start = start
        self.transport = transport
        self.token = CancellationToken()
        self.forced = False
        self._ctx: RunContext[Any] | None = None
        self._stop_requested = False
        self._pending_messages: list[TaskSteeredEvent] = []
        self._answers: dict[str, tuple[anyio.Event, list[str]]] = {}

    def stopping(self) -> bool:
        return self._stop_requested

    async def ask(self, question_id: str, question: str) -> str:
        answered = anyio.Event()
        answer: list[str] = []
        self._answers[question_id] = (answered, answer)
        await self.transport.send(
            TaskQuestionAskedEvent(
                task_id=self.start.task_id, agent_name=self.start.agent_name, question_id=question_id, question=question
            )
        )
        await answered.wait()
        return answer[0]

    def steer(self, ctx: RunContext[Any], message: TaskSteeredEvent) -> None:
        """Queue the delegating agent's message on the task's run, with the authority the message carries.

        A run that has read its last queued messages drops it, as a local task does.
        """
        enqueue_while_open(ctx, task_message(message.message, message.task_authority), priority='asap')

    async def wrap_run(self, ctx: RunContext[Any], *, handler: WrapRunHandler) -> Any:
        self._ctx = ctx
        for message in self._pending_messages:
            self.steer(ctx, message)
        self._pending_messages.clear()
        try:
            return await handler()
        finally:
            self._ctx = None

    async def receive(self) -> None:
        """Handle the messages the delegating run sends the running task, until cancelled."""
        mailbox = task_mailbox(self.start.task_id, 'worker')
        while True:
            message = await self.transport.receive(mailbox)
            match message:
                case TaskSteeredEvent():
                    self._handle_message(message)
                case TaskAnsweredEvent():
                    self._handle_answer(message)
                case TaskCancelRequestedEvent():
                    self._handle_cancel_request()
                case _:
                    assert isinstance(message, TaskForceCancelRequestedEvent), f'Unexpected message {message.kind!r}.'
                    self.forced = True
                    self.token.cancel()

    def _handle_message(self, message: TaskSteeredEvent) -> None:
        if self._ctx is None:
            self._pending_messages.append(message)
        else:
            self.steer(self._ctx, message)

    def _handle_answer(self, message: TaskAnsweredEvent) -> None:
        if (waiter := self._answers.pop(message.question_id, None)) is not None:
            answered, answer = waiter
            answer.append(message.answer)
            answered.set()

    def _handle_cancel_request(self) -> None:
        self._stop_requested = True
        if self._ctx is None:
            self.token.cancel()
        # A task waiting for an answer makes no model request to stop before, so stop waiting.
        for answered, answer in self._answers.values():
            answer.append(CANCELLED_ANSWER)
            answered.set()
        self._answers.clear()


class _ForwardingWorkerLink(_WorkerLink):
    """A worker link that also forwards every event of the sub-agent's run to the delegating run."""

    async def on_event(self, ctx: RunContext[Any], *, event: AgentStreamEvent) -> None:
        await self.transport.send(
            TaskProgressEvent(task_id=self.start.task_id, agent_name=self.start.agent_name, event=event)
        )


def _seconds_until(deadline: datetime | None) -> float | None:
    """The seconds left until the delegating run's `deadline`, as the sub-agent run's `timeout`, or `None` without one."""
    return None if deadline is None else (deadline - datetime.now(UTC)).total_seconds()


@dataclass(kw_only=True)
class SubAgentWorker(Generic[AgentDepsT]):
    """Serves sub-agents to delegating agents in other processes, over a transport.

    Run `serve` in the process that hosts the agents. The delegating agent's `SubAgents` lists them as
    `RemoteSubAgent`s with the same names, and reaches them through the same transport.

    The worker keeps the conversations of tasks, up to `max_conversations`, so a delegating run can
    resume them.
    """

    agents: Mapping[str, AbstractAgent[AgentDepsT, object]]
    """The agents this worker serves, by the name delegating agents reach them by.

    The delegating run sends its usage limits, what's left of them when its usage is forwarded, and its
    deadline with each task, and the worker applies them to the task's run. `RemoteSubAgent` has no
    per-delegate run controls, so a remote task runs under the delegating run's limits and deadline alone.
    """

    transport: SubAgentTransport
    """The transport the delegating agents send tasks over."""

    deps: AgentDepsT
    """The deps every task's run gets. Deps never cross the transport."""

    retries: int = 0
    """How many times to run a task again when its run raises an error, starting over from its prompt.

    Cancellation, usage limits, and `UserError` are not retried.
    """

    max_conversations: int = 1000
    """How many task conversations to keep for resuming; the least recently used is forgotten first."""

    _histories: dict[str, list[ModelMessage]] = field(
        default_factory=dict[str, list[ModelMessage]], init=False, repr=False
    )

    def __post_init__(self) -> None:
        for name in self.agents:
            if (problem := validate_agent_name(name)) is not None:
                raise ValueError(problem)
        if self.retries < 0:
            raise ValueError(f'`retries` must be zero or more, got {self.retries}.')
        if self.max_conversations < 0:
            raise ValueError(f'`max_conversations` must be zero or more, got {self.max_conversations}.')

    async def serve(self) -> None:
        """Receive and run tasks for every agent, until cancelled."""
        async with anyio.create_task_group() as group:
            for name, agent in self.agents.items():
                # Serving the task authority mailbox is how this worker declares that it applies task authority.
                for applies_task_authority in (False, True):
                    mailbox = agent_mailbox(name, applies_task_authority=applies_task_authority)
                    group.start_soon(self._serve_agent, group, name, agent, mailbox)

    async def _serve_agent(
        self, group: anyio.abc.TaskGroup, name: str, agent: AbstractAgent[AgentDepsT, object], mailbox: str
    ) -> None:
        while True:
            start = await self.transport.receive(mailbox)
            if isinstance(start, TaskRequestEvent):
                group.start_soon(self._run, agent, start)
            else:
                _logger.warning(
                    'Sub-agent worker for %r skipped a %r message, which does not start a task.', name, start.kind
                )

    async def _run(self, agent: AbstractAgent[AgentDepsT, object], start: TaskRequestEvent) -> None:
        context_token = otel_context.attach(propagate.extract(start.trace_context))
        try:
            await self._run_task(agent, start)
        except Exception as exc:
            # One task's failure, from a misconfigured sub-agent or the transport, doesn't stop the worker,
            # which serves other tasks too. The delegating run is told if the transport still can.
            if isinstance(exc, UserError):
                error = str(exc)
            else:
                _logger.exception('Sub-agent task %s failed on its worker.', start.task_id)
                error = f'{type(exc).__name__}: {exc}'
            try:
                await self.transport.send(
                    TaskFailedEvent(task_id=start.task_id, agent_name=start.agent_name, error=error)
                )
            except Exception:
                _logger.exception('Could not report the failure of sub-agent task %s.', start.task_id)
        finally:
            otel_context.detach(context_token)
            while len(self._histories) > self.max_conversations:
                del self._histories[next(iter(self._histories))]

    async def _run_task(self, agent: AbstractAgent[AgentDepsT, object], start: TaskRequestEvent) -> None:
        link = (_ForwardingWorkerLink if start.forward_events else _WorkerLink)(start=start, transport=self.transport)
        settled: TaskSettledEvent | None = None
        try:
            try:
                await self.transport.send(TaskStartedEvent(task_id=start.task_id, agent_name=start.agent_name))
                async with task_group() as group:
                    group.start_soon(link.receive)
                    try:
                        with delegation_level(start.depth):
                            settled = await self._attempts(agent, start, link)
                    finally:
                        group.cancel_scope.cancel()
            except anyio.get_cancelled_exc_class():
                # The worker is stopping. Its delegating run would otherwise wait for this task forever, so it
                # gets the task's report if it settled, or else a failure.
                report = settled or TaskFailedEvent(
                    task_id=start.task_id,
                    agent_name=start.agent_name,
                    error='The worker serving this task stopped before it finished.',
                )
                with anyio.CancelScope(shield=True), anyio.move_on_after(_STOP_REPORT_SECONDS) as deadline:
                    try:
                        await self.transport.send(report)
                    except Exception:
                        _logger.exception('Could not report sub-agent task %s as its worker stopped.', start.task_id)
                if deadline.cancelled_caught:
                    _logger.error('Timed out reporting sub-agent task %s as its worker stopped.', start.task_id)
                raise
            assert settled is not None, 'the attempts returned, so the task settled'
            # Sent even if the worker stops meanwhile, which then waits for it, so the report is neither lost
            # nor followed by a failure. Bounded, so a transport that blocks can't keep the worker from stopping.
            with anyio.move_on_after(_STOP_REPORT_SECONDS, shield=True) as deadline:
                await self.transport.send(settled)
            if deadline.cancelled_caught:
                _logger.error('Timed out sending the report of sub-agent task %s.', start.task_id)
        finally:
            with anyio.move_on_after(_STOP_REPORT_SECONDS, shield=True) as deadline:
                try:
                    await self.transport.release(task_mailbox(start.task_id, 'worker'))
                except Exception:
                    # The task was reported, or is reported as failed: this is no failure of the task.
                    _logger.exception('Could not release the mailbox of sub-agent task %s.', start.task_id)
            if deadline.cancelled_caught:
                _logger.error('Timed out releasing the mailbox of sub-agent task %s.', start.task_id)

    async def _attempts(
        self, agent: AbstractAgent[AgentDepsT, object], start: TaskRequestEvent, link: _WorkerLink
    ) -> TaskSettledEvent:
        task_id, agent_name = start.task_id, start.agent_name
        history: list[ModelMessage] | None = None
        if isinstance(start, TaskResumedEvent):
            history = self._histories.get(task_id)
            if history is None:
                return TaskFailedEvent(
                    task_id=task_id, agent_name=agent_name, error='This worker has no conversation to resume.'
                )
        delegated = DelegatedTask(start.prompt, task_authority=start.task_authority)
        # Every attempt adds to one usage, so the usage limits and the reported usage cover them all.
        usage = RunUsage()
        attempt = 0
        while True:
            attempt += 1
            serving_model = ServingModelRecorder()
            try:
                result = await agent.run(
                    start.prompt,
                    message_history=history,
                    deps=self.deps,
                    usage=usage,
                    usage_limits=start.usage_limits,
                    timeout=_seconds_until(start.deadline),
                    capabilities=[delegated, link, serving_model],
                    cancellation_token=link.token,
                )
            except RunCancelled as exc:
                self._keep(task_id, exc.all_messages())
                return _stopped_report(start, exc, forced=link.forced, usage=usage)
            except UserError:
                raise
            except UsageLimitExceeded as exc:
                return TaskFailedEvent(task_id=task_id, agent_name=agent_name, error=str(exc), usage=usage)
            except Exception as exc:
                error = f'{type(exc).__name__}: {exc}'
                if attempt > self.retries:
                    return TaskFailedEvent(task_id=task_id, agent_name=agent_name, error=error, usage=usage)
                await self.transport.send(
                    TaskRetriedEvent(task_id=task_id, agent_name=agent_name, attempt=attempt + 1, error=error)
                )
                continue
            self._keep(task_id, result.all_messages())
            return await _report_result(start, result.output, serving_model, usage)

    def _keep(self, task_id: str, messages: list[ModelMessage]) -> None:
        # Re-inserted, so the dict stays ordered from least to most recently used.
        self._histories.pop(task_id, None)
        self._histories[task_id] = messages


def _stopped_report(start: TaskRequestEvent, exc: RunCancelled, *, forced: bool, usage: RunUsage) -> TaskSettledEvent:
    """The report of a task whose run was stopped by `exc`."""
    if isinstance(exc, RunTimedOut):
        # Not stopped by the delegating model, which would otherwise read the task as one it stopped: with clock
        # skew, this worker can reach the deadline before the delegating run does.
        return TaskFailedEvent(
            task_id=start.task_id,
            agent_name=start.agent_name,
            error="The delegating run's deadline passed before the task finished.",
            usage=usage,
        )
    return TaskCancelledEvent(task_id=start.task_id, agent_name=start.agent_name, forced=forced, usage=usage)


async def _report_result(
    start: TaskRequestEvent, output: object, serving_model: ServingModelRecorder, usage: RunUsage
) -> TaskSettledEvent:
    """The report of a task whose run returned `output`."""
    task_id, agent_name = start.task_id, start.agent_name
    if (reason := resumable_output_reason(output)) is not None:
        # The delegating run can't check on a request the run left pending, so it's cancelled.
        await cancel_pending_output(output, serving_model)
        return TaskFailedEvent(
            task_id=task_id,
            agent_name=agent_name,
            error=unresumable_output_message(agent_name, reason),
            usage=usage,
        )
    return TaskCompletedEvent(task_id=task_id, agent_name=agent_name, output=str(output), usage=usage)
