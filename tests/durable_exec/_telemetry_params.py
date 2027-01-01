"""Request parameters with telemetry ids, for the engines' tests of what a durable boundary sends or hashes."""

from __future__ import annotations

from pydantic_ai._instrumentation import restore_telemetry_ids
from pydantic_ai.models import ModelRequestParameters


def run_params(content_ids: bool, rebuilt: bool) -> ModelRequestParameters:
    """The parameters a run builds, or what a request hook that returns fresh ones leaves of them."""
    built = ModelRequestParameters(
        deferred_capability_ids={'docs'},
        _telemetry_mcp_url_ids=set(),
        _telemetry_mcp_url_tool_names=set(),
        _telemetry_content_capability_ids={'docs'} if content_ids else set[str](),
    )
    return restore_telemetry_ids(ModelRequestParameters(), built) if rebuilt else built
