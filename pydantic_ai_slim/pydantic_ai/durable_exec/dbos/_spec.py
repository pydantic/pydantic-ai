from __future__ import annotations

from dbos._error import DBOSUnexpectedStepError, DBOSWorkflowCancelledError, DBOSWorkflowConflictIDError

from pydantic_ai.durable_exec._codec import IDENTITY_CODEC
from pydantic_ai.durable_exec._spec import DurabilityEngineSpec

# Module-level so the deprecated `DBOSAgent` can read it without importing `DBOSDurability`, whose module imports the agent's.
DBOS_ENGINE_SPEC = DurabilityEngineSpec(
    engine_name='DBOS',
    durable_unit_noun='step',
    durable_unit_plural='steps',
    durable_container_noun='workflow',
    codec=IDENTITY_CODEC,
    unsupported_runtime_toolset_kinds=frozenset({'mcp', 'dynamic'}),
    wrapped_toolset_kinds=frozenset({'mcp', 'dynamic'}),
    toolset_lifecycles={'mcp': 'enter-in-durable-unit', 'dynamic': 'enter-never'},
    tool_call_result_upgrade_lenient=True,
    journal_discovery=True,
    sequential_tools_in_durable_context=False,
    tool_config_key=None,
    # Recovery re-runs the workflow function and matches each step to its recorded output by
    # position, raising `DBOSUnexpectedStepError` when a replay calls a different step there.
    replays_orchestrator_code=True,
    # DBOS numbers steps as they start (https://github.com/pydantic/pydantic-ai/issues/14500).
    steps_identified_by_start_order=True,
    # `DBOS.cancel_workflow()` aborts the run with one of these `BaseException`s rather than a
    # `CancelledError`: `DBOSWorkflowCancelledError` when a step starts (or a preemptible step is
    # aborted), and, since dbos 3.2, `DBOSWorkflowConflictIDError` when a step that was running as
    # the workflow was cancelled tries to record its result after the cancel handed ownership off.
    cancellation_error_types=(DBOSWorkflowCancelledError, DBOSWorkflowConflictIDError),
    nondeterminism_error_types=(DBOSUnexpectedStepError,),
    # A failed step records its error, which recovery raises again.
    _records_unit_failures=True,
    # A concurrent unit is a workflow of its own, started by a step of the run's workflow.
    _records_concurrent_units=True,
)
