"""Status messages Pydantic AI writes as the `content` of a `ToolReturnPart` when a tool isn't run or its result isn't used."""

from __future__ import annotations as _annotations

from typing import Final

FINAL_RESULT_PROCESSED: Final = 'Final result processed.'
RETRY_WINS: Final = 'Output not used as the final result - addressing tool retries from this round first.'
OUTPUT_SKIPPED_FINAL_ALREADY_PROCESSED: Final = 'Output tool not used - a final result was already processed.'
OUTPUT_NOT_FINAL_RESULT: Final = 'Output tool processed, but its value will not be the final result of the agent run.'
OUTPUT_EXECUTION_FAILED: Final = 'Output tool not used - output function execution failed.'
OUTPUT_VALIDATION_FAILED: Final = 'Output tool not used - output failed validation.'
TOOL_SKIPPED_FINAL_ALREADY_PROCESSED: Final = 'Tool not executed - a final result was already processed.'
# A call the tool deferred while running may have started work elsewhere, so it isn't said not to have run.
DEFERRED_CALL_FINAL_ALREADY_PROCESSED: Final = (
    'Tool call deferred - the run ended on a final result before its result was collected.'
)

TOOL_STATUS_TEXTS: Final = frozenset(
    {
        FINAL_RESULT_PROCESSED,
        RETRY_WINS,
        OUTPUT_SKIPPED_FINAL_ALREADY_PROCESSED,
        OUTPUT_NOT_FINAL_RESULT,
        OUTPUT_EXECUTION_FAILED,
        OUTPUT_VALIDATION_FAILED,
        TOOL_SKIPPED_FINAL_ALREADY_PROCESSED,
        DEFERRED_CALL_FINAL_ALREADY_PROCESSED,
    }
)
"""Every status message above, to tell them from text a tool returned, in history from any run."""


def pending_output_refusal(work: int, *, queued: bool, tool_name: str | None) -> str:
    """The retry an output gets while `work` pieces of work the run waits for run, or content is queued for the model.

    Counts the work rather than naming it: a work's name is a display label, which may not be meant for the model.
    `tool_name` is the output tool to call again, `None` for an output a function tool submitted.
    """
    pending: list[str] = []
    if work:
        pending.append(
            'work this run started is still running'
            if work == 1
            else f'{work} pieces of work this run started are still running'
        )
    if queued:
        pending.append('new messages arrived for you')
    again = 'Give your final result again' if tool_name is None else f'Call `{tool_name}` again with your final result'
    if queued:
        return (
            f'Output not used as the final result - {" and ".join(pending)}. {again} once you have read what follows.'
        )
    # Nothing follows in this request: the work's result arrives later.
    return (
        f'Output not used as the final result - {pending[0]}. {again} once its result has arrived; '
        'meanwhile you can work on something else.'
    )
