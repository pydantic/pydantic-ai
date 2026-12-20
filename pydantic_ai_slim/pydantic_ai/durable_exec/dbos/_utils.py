from collections.abc import Awaitable, Callable, Generator
from contextlib import contextmanager

import anyio
from dbos import DBOS
from pydantic import ConfigDict, with_config
from typing_extensions import TypedDict

from pydantic_ai._agent_graph import set_agent_graph_sleep
from pydantic_ai.durable_exec._toolset import guard_run_context
from pydantic_ai.tools import AgentDepsT, RunContext


class StepConfig(TypedDict, total=False):
    """Configuration for a step in the DBOS workflow."""

    retries_allowed: bool
    interval_seconds: float
    max_attempts: int
    backoff_rate: float

    should_retry: Callable[[BaseException], bool | Awaitable[bool]]
    """Called with the exception a step raised to decide whether DBOS should retry it.

    If it returns `False` (or an awaitable resolving to `False`), DBOS re-raises the exception immediately without
    further retries. Only consulted when `retries_allowed` is set. Under `DBOSDurability`, an error a retry can't fix
    ([`NON_RETRYABLE_ERRORS`][pydantic_ai.durable_exec.NON_RETRYABLE_ERRORS]) is still never retried, whatever this
    returns, and a model error's `retry_after` is only waited out when this allows a retry.

    It may be called more than once for the same error, so make it a pure function of the error.
    """

    preemptible: bool
    """If `True`, DBOS cancels the step if its workflow is cancelled, instead of letting it run to completion."""

    timeout_seconds: float
    """If set, DBOS cancels the step and raises `DBOSStepTimeoutError` if it runs for longer than this many seconds.

    With `retries_allowed`, the `DBOSStepTimeoutError` is retried like any other error, and each retry attempt gets a
    fresh timeout. On a model step, the timeout covers the whole response, including the event stream handler that
    consumes it. The timeout has no effect outside a workflow, where the step runs as a normal function call.
    """


@with_config(ConfigDict(extra='forbid'))
class ChildWorkflowConfig(TypedDict, total=False):
    """Configuration for a tool call run as a DBOS child workflow."""

    workflow_timeout_sec: float
    """Passed to DBOS's `SetWorkflowTimeout` when the child workflow starts.

    When it expires, DBOS cancels the child workflow and the tool call raises `DBOSAwaitedWorkflowCancelledError`.
    """


def guard_enqueue_in_workflow(ctx: RunContext[AgentDepsT]) -> RunContext[AgentDepsT]:
    """Guard `ctx.enqueue()` inside a workflow's step-wrapped tool call.

    Recovery replays a step's recorded output without re-executing the tool, so the guard records an
    in-step enqueued message in a step result that carries it, and raises in any other step, where it
    would be silently dropped. Outside a workflow, steps degrade to
    plain calls and enqueueing keeps working, so the original context is returned.
    """
    if DBOS.workflow_id is None:
        return ctx
    return guard_run_context(ctx, unit_noun='step', container_noun='workflow')


def in_workflow_code() -> bool:
    """Whether this is a DBOS workflow's own code, rather than a step's or code outside any workflow."""
    return DBOS.workflow_id is not None and DBOS.step_id is None


async def sleep_in_workflow(seconds: float) -> None:
    # DBOS rejects its durable sleep inside a step, which a nested run can reach through the
    # inherited `ContextVar`, so only workflow code sleeps durably.
    if in_workflow_code():
        await DBOS.sleep_async(seconds)
    else:
        await anyio.sleep(max(seconds, 0))


@contextmanager
def using_durable_sleep() -> Generator[None]:
    """Make agent-graph waits (e.g. between background-mode polls) durable `DBOS.sleep_async` steps in workflow code.

    Recovery then skips completed waits instead of sleeping them again. Outside a workflow the
    agent graph's sleep is left as is.
    """
    if not in_workflow_code():
        yield
        return
    with set_agent_graph_sleep(sleep_in_workflow):
        yield
