"""Isolate the bare retry workflow from the test module's sandbox imports."""

from __future__ import annotations

# AnyIO looks up asyncio in the sandbox's sys.modules.
import asyncio  # pyright: ignore[reportUnusedImport]  # noqa: F401
from contextlib import nullcontext
from datetime import timedelta

from temporalio import activity, workflow

from pydantic_ai import Agent, ModelMessage, ModelResponse, UserError
from pydantic_ai.capabilities import RetryOnModelErrors
from pydantic_ai.exceptions import ModelOverloadedError
from pydantic_ai.models.function import AgentInfo, FunctionModel


async def _terminal_retry_model(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
    raise ModelOverloadedError('unavailable', 'overloaded', retry_after=0.01)


_terminal_retry_agent = Agent(FunctionModel(_terminal_retry_model), capabilities=[RetryOnModelErrors(max_attempts=3)])


@activity.defn
async def finish_terminal_retry(message: str) -> str:
    return message


@workflow.defn
class TerminalRetryWorkflow:
    @workflow.run
    async def run(self, custom_sleep: bool) -> str:
        message: str | None = None
        with Agent.using_sleep(workflow.sleep) if custom_sleep else nullcontext():
            try:
                await _terminal_retry_agent.run('hello')
            except UserError as exc:
                message = str(exc)
        assert message is not None, 'expected the model attempt limit'
        return await workflow.execute_activity(
            finish_terminal_retry, message, start_to_close_timeout=timedelta(seconds=5)
        )
