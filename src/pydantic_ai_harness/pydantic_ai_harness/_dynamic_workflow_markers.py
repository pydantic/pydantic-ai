"""Marker on `DynamicWorkflow`'s `run_workflow` tool, so other capabilities recognize it without `pydantic_monty`.

A leaf module: `PlanMode` denies workflows by this marker without pulling in the optional `dynamic-workflow` extra.
"""

from __future__ import annotations

RUN_WORKFLOW_METADATA_KEY = 'dynamic_workflow_run'
"""Set to `True` in the `metadata` of `DynamicWorkflow`'s `run_workflow` tool, whatever it is named."""
