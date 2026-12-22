"""Task control for `SubAgents(task_control=TaskControl())`: the child side of a task, remote tasks, and created agents.

The design of task control -- typed task messages that listeners can rewrite or veto, transports and
workers for agents in other processes, and agents the model creates -- is a port of Vstorm's
[subagents-pydantic-ai](https://github.com/vstorm-co/subagents-pydantic-ai) (MIT licensed, copyright
(c) 2026 Vstorm), rewritten on `DelegationTasks`.
"""

from __future__ import annotations

import asyncio
import logging
import re
from abc import ABC, abstractmethod
from collections.abc import AsyncGenerator, Callable, Mapping, Sequence
from contextlib import asynccontextmanager
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Generic, TypeAlias
from uuid import uuid4

import anyio
import anyio.abc
from opentelemetry import propagate
from opentelemetry.util.types import AttributeValue

from pydantic_ai import Agent, RunContext
from pydantic_ai.agent import AbstractAgent
from pydantic_ai.capabilities import AbstractCapability
from pydantic_ai.exceptions import RunCancelled
from pydantic_ai.models import ModelRequestContext
from pydantic_ai.tools import AgentDepsT
from pydantic_ai.toolsets import AgentToolset, FunctionToolset
from pydantic_ai.usage import RunUsage
from pydantic_ai_harness.sub_agents._events import (
    AgentCreatedEvent,
    ParentMessageEvent,
    TaskAnsweredEvent,
    TaskBackgroundedEvent,
    TaskCancelledEvent,
    TaskCompletedEvent,
    TaskFailedEvent,
    TaskForceCancelRequestedEvent,
    TaskProgressEvent,
    TaskQuestionAskedEvent,
    TaskRequestEvent,
    TaskSettledEvent,
    task_mailbox,
)
from pydantic_ai_harness.sub_agents._parent_message import InstructionsAuthority, TaskAuthority, checked_task_authority
from pydantic_ai_harness.sub_agents._tasks import (
    ASK_PARENT_TOOL_NAME,
    CANCELLED_ANSWER,
    STOPPED_OUTPUT,
    DelegationTask,
    DelegationTasks,
)

if TYPE_CHECKING:
    from pydantic_ai_harness.sub_agents._transport import SubAgentTransport

_logger = logging.getLogger(__name__)

_NAME_RE = re.compile(r'[A-Za-z0-9_-]{1,64}')
_TEARDOWN_SECONDS = 5.0
"""How long a remote task's teardown may take to stop its worker and release its mailbox."""


@dataclass(frozen=True, kw_only=True)
class TaskTelemetry:
    """Records `SubAgents`' own decisions, which core's spans don't show, on the delegating run's trace.

    Core's spans show the tool calls; these show what a listener or a limit decided about them. Text that can quote
    a prompt, such as a veto reason, a question, an answer, or an agent name the model chose, is recorded only as
    content.
    """

    ctx: RunContext[object]
    """The delegating run's context, as the context of the capability its decisions are recorded for."""
    configured_names: frozenset[str] = frozenset()
    """Agent names the application configured. Any other name was chosen by the model, by creating that agent, so it
    is recorded only as content."""

    def agent_name_attributes(self, agent_name: str) -> tuple[dict[str, str], dict[str, str]]:
        """`pydantic_ai.sub_agents.agent_name` as `(attributes, content)`: an attribute only for a configured agent."""
        name = {'pydantic_ai.sub_agents.agent_name': agent_name}
        return (name, {}) if agent_name in self.configured_names else ({}, name)

    def decision(
        self,
        name: str,
        *,
        agent_name: str,
        task_id: str | None = None,
        attributes: Mapping[str, AttributeValue] | None = None,
        content: Mapping[str, AttributeValue] | None = None,
        after_tool_call: bool = False,
    ) -> None:
        """Record the decision `sub_agents {name}`, with the agent's name and the task's ID.

        `after_tool_call` is for a decision made after the tool call that led to it returned, such as a background
        task settling: it goes under the run's span, linked to that call's span, not under the ended call's span.
        """
        name_attributes, name_content = self.agent_name_attributes(agent_name)
        recorded = {**name_attributes, **(attributes or {})}
        if task_id is not None:
            recorded['pydantic_ai.sub_agents.task_id'] = task_id
        content = {**name_content, **(content or {})}
        instrumentation = self.ctx.instrumentation
        if after_tool_call:
            with instrumentation.open_span(
                f'sub_agents {name}', attributes=recorded, content=content, parent='run', link_tool_call=True
            ):
                pass
        else:
            instrumentation.record_decision(f'sub_agents {name}', attributes=recorded, content=content)

    def vetoed(self, event: ParentMessageEvent | AgentCreatedEvent) -> None:
        """Record that a listener vetoed `event`, with its reason as content: it can quote what was vetoed."""
        self.decision(
            'vetoed',
            agent_name=event.agent_name,
            task_id=event.task_id if isinstance(event, ParentMessageEvent) else None,
            attributes={'pydantic_ai.sub_agents.event': event.kind},
            content=None if event.veto_reason is None else {'pydantic_ai.sub_agents.veto_reason': event.veto_reason},
        )

    def backgrounded(self, event: TaskBackgroundedEvent) -> None:
        """Record that a task moved to the background, and why."""
        self.decision(
            'task backgrounded',
            agent_name=event.agent_name,
            task_id=event.task_id,
            attributes={'pydantic_ai.sub_agents.reason': event.reason},
        )


def validate_agent_name(name: str) -> str | None:
    """Why `name` can't name a remote or created sub-agent, or `None` if it can."""
    if _NAME_RE.fullmatch(name):
        return None
    return f'Sub-agent name {name!r} must be 1 to 64 letters, digits, `_` or `-`.'


@asynccontextmanager
async def task_group() -> AsyncGenerator[anyio.abc.TaskGroup]:
    """An anyio task group that raises a single error as is, rather than in an `ExceptionGroup`."""
    try:
        async with anyio.create_task_group() as group:
            yield group
    except BaseExceptionGroup as errors:
        if len(errors.exceptions) == 1 and not isinstance(errors.exceptions[0], BaseExceptionGroup):
            raise errors.exceptions[0] from None
        # Several of the group's tasks failed together, such as a run and the forwarding of its events.
        raise  # pragma: no cover


@dataclass(frozen=True, kw_only=True)
class RemoteSubAgent:
    """A sub-agent that a `SubAgentWorker` in another process serves, reached through `TaskControl.transport`.

    The worker runs the agent with its own model, tools and deps; this side only knows its name and
    what it is for.
    """

    name: str
    """The name the model delegates to, and the worker serves it under. 1 to 64 letters, digits, `_` or `-`."""

    description: str | None = None
    """What the agent is good at, for the system-prompt listing."""

    resumable: bool = True
    """Whether a finished task can be resumed, continuing the conversation the worker keeps.

    The conversation lives in the worker that ran the task, so serve each remote agent name from one
    worker: another worker that picks up the follow-up fails the task, having no conversation to resume.
    """

    can_ask_questions: bool = True
    """Whether the agent gets an `ask_parent` tool to ask the delegating agent a question."""

    task_authority: TaskAuthority = 'none'
    """How much authority the delegating model's task and messages carry with the agent, as `SubAgent.task_authority`.

    The worker applies it to the run it serves. At `'none'`, only a worker that applies task authority picks the task
    up: a worker from before this setting is never sent it, so the task fails after `TaskControl.accept_timeout`."""

    def __post_init__(self) -> None:
        if (problem := validate_agent_name(self.name)) is not None:
            raise ValueError(problem)
        checked_task_authority(self.task_authority)


@dataclass(kw_only=True, frozen=True)
class TaskControl:
    """Lets delegations outlive the tool call, and gives the model tools to manage them.

    Every run gets a `DelegationTasks` owner unless the application bound one, so `delegate_task` takes
    `background` and `resume`, and the model gets `list_tasks`, `message_task`, `answer_task` and
    `cancel_task`. A sub-agent gets an `ask_parent` tool (`SubAgent.can_ask_questions`). Each step of a
    task is a `SubAgentMessageEvent` that listeners can rewrite or veto, and the reports of background
    tasks arrive as messages: a top-level run that would end while its own background tasks work waits
    for them.
    """

    remote_agents: Sequence[RemoteSubAgent] = ()
    """Sub-agents a `SubAgentWorker` in another process serves, reached through `transport`."""

    transport: SubAgentTransport | None = None
    """How messages reach the `SubAgentWorker` serving `remote_agents`. Required with `remote_agents`."""

    accept_timeout: float | None = 30.0
    """How many seconds a remote task waits for a worker to pick it up before it fails, or `None` to wait
    indefinitely."""

    auto_background_after: float | None = None
    """How many seconds `delegate_task` waits for a task before it returns a receipt and lets the task
    continue in the background. `None` waits until the task settles."""

    max_running_tasks: int | None = None
    """The most tasks a conversation may have running when it starts another, across its whole delegation
    tree, or `None` for no limit."""

    forward_events: bool = False
    """Forward the events of every task's run into the delegating run's event stream, as
    `TaskProgressEvent`s."""

    def __post_init__(self) -> None:
        if self.remote_agents and self.transport is None:
            raise ValueError('`remote_agents` need a `transport` to reach the `SubAgentWorker` that serves them.')
        names = [remote.name for remote in self.remote_agents]
        if duplicate := next((name for name in names if names.count(name) > 1), None):
            raise ValueError(f'Duplicate sub-agent name {duplicate!r}.')
        if self.max_running_tasks is not None and self.max_running_tasks < 1:
            raise ValueError('`max_running_tasks` must be at least 1, or `None`.')


@dataclass(kw_only=True)
class DynamicAgentSpec:
    """What the model asked for when it called `create_agent`."""

    name: str
    """The new sub-agent's name."""

    description: str
    """What the sub-agent is for."""

    instructions: str
    """The sub-agent's instructions, written by the model.

    With `DynamicAgents.instructions_authority='none'`, the default, the sub-agent receives them from `SubAgents` as
    the delegating agent's message at the start of each conversation, ahead of its task, as the factory leaves them:
    it can rewrite this field, or empty it to have none delivered. A factory that also puts them in the agent's own
    instructions gives text the model wrote the operator's authority."""

    model: str | None
    """The `SubAgents.models` key the sub-agent runs on, or `None` for the delegating run's model."""

    instructions_authority: InstructionsAuthority = 'none'
    """The `DynamicAgents.instructions_authority` of the settings that created the sub-agent.

    With `'none'`, `SubAgents` delivers `instructions` itself, so a factory leaves them out of the agent's own
    instructions. With `'operator'`, `SubAgents` doesn't deliver them, and a factory that wants the agent to have them
    makes them its own instructions."""


DynamicAgentFactory: TypeAlias = 'Callable[[DynamicAgentSpec], AbstractAgent[AgentDepsT, Any]]'
"""Builds the agent for a sub-agent the model created with `create_agent`."""


@dataclass(kw_only=True, frozen=True)
class DynamicAgents(Generic[AgentDepsT]):
    """Lets the model create sub-agents during a run, with a `create_agent` tool.

    A created sub-agent is delegated to like any other, by the run that created it, until that run ends.
    """

    models: Sequence[str] = ()
    """The `SubAgents.models` keys the model may run a created sub-agent on; the first is the default.
    Empty: created sub-agents run on the delegating run's model."""

    max_agents: int = 5
    """How many sub-agents one run may create."""

    factory: DynamicAgentFactory[AgentDepsT] | None = None
    """Builds the agent. The default is an `Agent` with no instructions or tools of its own, on the model `SubAgents`
    routes the delegation to, or with the requested instructions as its own under
    `instructions_authority='operator'`.

    The model wrote the spec's name and description. Tracing records an agent's own `name` and `description`
    even without content, so the default agent has neither.
    """

    instructions_authority: InstructionsAuthority = 'none'
    """How much authority the instructions the model writes for a created sub-agent carry with it.

    `'none'`: `SubAgents` delivers them as the delegating agent's message, data in a
    `<pyai:data kind="subagents.parent_message">` frame, at the start of each conversation ahead of the task, and the
    default factory's agent has no instructions of its own. They arrive
    once, in the conversation's opening message, so history trimming or compaction applied to a stored task
    conversation can drop them from a later resume.
    `'operator'`: the default factory makes them the agent's own instructions, which the sub-agent follows as the
    operator's, and `SubAgents` doesn't deliver them; a custom `factory` decides what to do with them."""

    task_authority: TaskAuthority = 'none'
    """How much authority the model's task and messages carry with a created sub-agent, as `SubAgent.task_authority`."""

    def __post_init__(self) -> None:
        checked_task_authority(self.task_authority)


def default_factory(spec: DynamicAgentSpec) -> AbstractAgent[object, str]:
    """An agent with no instructions, tools or model of its own.

    It takes no name or description from the spec: the model wrote them, and tracing records both.
    """
    return Agent(deps_type=object)


def operator_factory(spec: DynamicAgentSpec) -> AbstractAgent[object, str]:
    """An agent with the requested instructions as its own, and no tools or model of its own.

    The default factory under `DynamicAgents.instructions_authority='operator'`.
    """
    return Agent(deps_type=object, instructions=spec.instructions)


class TaskLink(AbstractCapability[Any], ABC):
    """Joins a sub-agent's run to its delegating run: an `ask_parent` tool, and stopping when asked to."""

    _telemetry_internal = True

    def __init__(self, *, can_ask: bool) -> None:
        self.can_ask = can_ask
        self._asking = anyio.Lock()

    def get_toolset(self) -> AgentToolset[Any] | None:
        if not self.can_ask:
            return None
        toolset = FunctionToolset[Any]()
        toolset.add_function(self.ask_parent, takes_ctx=False, name=ASK_PARENT_TOOL_NAME)
        return toolset

    async def ask_parent(self, question: str) -> str:
        """Ask the agent that delegated this task to you a question, and wait for its answer.

        Only ask when you can't reasonably continue without the answer.

        Args:
            question: The question, with the context the other agent needs to answer it.
        """
        # The delegating side tracks one question per task, so questions take turns.
        async with self._asking:
            if self.stopping():
                return CANCELLED_ANSWER
            return await self.ask(uuid4().hex[:12], question)

    async def before_model_request(
        self, ctx: RunContext[Any], request_context: ModelRequestContext
    ) -> ModelRequestContext:
        if self.stopping():
            ctx.cancel()
            # The cancellation reaches the task driving the run at its next checkpoint; wait for it here,
            # so the request is never sent.
            await anyio.sleep_forever()
        return request_context

    @abstractmethod
    def stopping(self) -> bool:
        """Whether the delegating run asked the task to stop."""
        raise NotImplementedError

    @abstractmethod
    async def ask(self, question_id: str, question: str) -> str:
        """Put `question` to the delegating run and return its answer."""
        raise NotImplementedError


class LocalTaskLink(TaskLink):
    """The link of a task running in the delegating run's process."""

    def __init__(
        self, *, owner: DelegationTasks, record: DelegationTask, can_ask: bool, telemetry: TaskTelemetry
    ) -> None:
        super().__init__(can_ask=can_ask)
        self.owner = owner
        self.record = record
        self.telemetry = telemetry

    def stopping(self) -> bool:
        return self.owner.stop_requested(self.record.id)

    async def ask(self, question_id: str, question: str) -> str:
        record = self.record
        event = TaskQuestionAskedEvent(
            task_id=record.id, agent_name=record.agent_name, question_id=question_id, question=question
        )
        answer = await put_question(self.owner, record, event, self.telemetry)
        return answer.answer


async def put_question(
    owner: DelegationTasks, record: DelegationTask, event: TaskQuestionAskedEvent, telemetry: TaskTelemetry
) -> TaskAnsweredEvent:
    """Get a task's question answered: by a listener of the delegating run, or else by its model."""
    event = await owner.publish(record, event)
    if event.answer is not None:
        answer = await owner.publish(
            record,
            TaskAnsweredEvent(
                task_id=record.id, agent_name=record.agent_name, question_id=event.question_id, answer=event.answer
            ),
        )
        if not answer.vetoed:
            telemetry.decision(
                'question answered',
                agent_name=record.agent_name,
                task_id=record.id,
                content={
                    'pydantic_ai.sub_agents.question': event.question,
                    'pydantic_ai.sub_agents.answer': answer.answer,
                },
            )
            return answer
        telemetry.vetoed(answer)
    if record.status == 'running' and not record.background:
        # The delegating model can only answer once the delegation tool call waiting for the task returns.
        backgrounded = TaskBackgroundedEvent(task_id=record.id, agent_name=record.agent_name, reason='question')
        await owner.publish(record, backgrounded)
        telemetry.backgrounded(backgrounded)
        owner.background(record.id)
    text = await owner.ask(record.id, question_id=event.question_id, question=event.question)
    return TaskAnsweredEvent(
        task_id=record.id, agent_name=record.agent_name, question_id=event.question_id, answer=text
    )


@asynccontextmanager
async def reporting_settlement(owner: DelegationTasks, record: DelegationTask) -> AsyncGenerator[None]:
    """Publish how a task's run ended when it didn't settle normally, as `TaskCancelledEvent` or `TaskFailedEvent`.

    The exception is re-raised. A local and a remote task report it alike.
    """
    try:
        yield
    except (asyncio.CancelledError, RunCancelled):
        forced = not owner.stop_requested(record.id)
        with anyio.move_on_after(_TEARDOWN_SECONDS, shield=True):
            await owner.publish(
                record, TaskCancelledEvent(task_id=record.id, agent_name=record.agent_name, forced=forced)
            )
        raise
    except Exception as exc:
        error = f'{type(exc).__name__}: {exc}'
        await owner.publish(record, TaskFailedEvent(task_id=record.id, agent_name=record.agent_name, error=error))
        raise


async def run_remote(
    *,
    owner: DelegationTasks,
    record: DelegationTask,
    start: TaskRequestEvent,
    transport: SubAgentTransport,
    accept_timeout: float | None,
    usage: RunUsage | None,
    telemetry: TaskTelemetry,
) -> str:
    """Send a task to the worker serving its agent, and relay what it sends back until it settles."""
    mailbox = task_mailbox(record.id, 'parent')
    settled: TaskSettledEvent | None = None
    try:
        async with reporting_settlement(owner, record):
            settled = await _relay(owner, record, start, transport, mailbox, accept_timeout, telemetry)
        if settled is None:
            assert accept_timeout is not None, 'only a timeout ends the wait for a worker'
            telemetry.decision(
                'task not accepted',
                agent_name=record.agent_name,
                task_id=record.id,
                attributes={'pydantic_ai.sub_agents.accept_timeout': accept_timeout},
            )
            error = (
                f'No worker picked up the task within {accept_timeout}s, so sub-agent {record.agent_name!r} '
                'is unavailable. Do the task another way.'
            )
            await owner.publish(record, TaskFailedEvent(task_id=record.id, agent_name=record.agent_name, error=error))
            record.outcome = 'failed'
            return error
        return await _settle_remote(owner, record, settled, usage)
    finally:
        # What ended the task matters more to the delegating run than a failed cleanup, so cleanup errors are logged.
        # Bounded, so a transport that blocks can't keep the delegating run from ending.
        with anyio.move_on_after(_TEARDOWN_SECONDS, shield=True) as deadline:
            if settled is None:
                # The task is ending without its worker's report, so stop it rather than leave it running there.
                # This is teardown, not a decision listeners could veto.
                telemetry.decision('remote task stopped', agent_name=record.agent_name, task_id=record.id)
                try:
                    await transport.send(TaskForceCancelRequestedEvent(task_id=record.id, agent_name=record.agent_name))
                except Exception:
                    _logger.exception('Could not stop remote sub-agent task %s on its worker.', record.id)
            try:
                await transport.release(mailbox)
            except Exception:
                _logger.exception('Could not release the mailbox of remote sub-agent task %s.', record.id)
        if deadline.cancelled_caught:
            _logger.error('Timed out stopping remote sub-agent task %s on its worker.', record.id)


async def _relay(
    owner: DelegationTasks,
    record: DelegationTask,
    start: TaskRequestEvent,
    transport: SubAgentTransport,
    mailbox: str,
    accept_timeout: float | None,
    telemetry: TaskTelemetry,
) -> TaskSettledEvent | None:
    """Send the task, then pass on what its worker sends until its report, or `None` if no worker picks it up."""
    propagate.inject(start.trace_context)
    await transport.send(start)
    try:
        with anyio.fail_after(accept_timeout):
            message = await transport.receive(mailbox)
    except TimeoutError:
        return None
    async with task_group() as group:
        while not isinstance(message, TaskSettledEvent):
            if isinstance(message, TaskQuestionAskedEvent):
                group.start_soon(_answer_remote, owner, record, message, transport, telemetry)
            elif isinstance(message, TaskProgressEvent):
                await owner.publish(record, message, observe=False)
                await owner.notify(record, message.event)
            else:
                await owner.publish(record, message)
            message = await transport.receive(mailbox)
        group.cancel_scope.cancel()
    return message


async def _answer_remote(
    owner: DelegationTasks,
    record: DelegationTask,
    question: TaskQuestionAskedEvent,
    transport: SubAgentTransport,
    telemetry: TaskTelemetry,
) -> None:
    await transport.send(await put_question(owner, record, question, telemetry))


async def _settle_remote(
    owner: DelegationTasks, record: DelegationTask, message: TaskSettledEvent, usage: RunUsage | None
) -> str:
    if message.usage is not None and usage is not None:
        # usage-attribution: a remote sub-agent's run reports its usage on its worker's own span
        usage.incr(message.usage)
    message = await owner.publish(record, message)
    if isinstance(message, TaskCompletedEvent):
        return message.output
    if isinstance(message, TaskCancelledEvent):
        record.outcome = 'cancelled'
        return STOPPED_OUTPUT
    assert isinstance(message, TaskFailedEvent), f'Unexpected report {message.kind!r}.'
    record.outcome = 'failed'
    return message.error
