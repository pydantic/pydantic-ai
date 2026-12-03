"""Validation of per-run toolsets for durable execution engines.

Durable execution engines (DBOS, Prefect, Temporal) durably wrap the *executing* toolsets an agent is
constructed with — function tools become steps/tasks/activities and MCP servers get their I/O
checkpointed — so their side effects are recorded and replayed deterministically. Toolsets passed
per-run via `run(toolsets=...)` arrive after that wrapping has happened (and, for Temporal, after
activities have been registered with the worker), so an *executing* runtime toolset would run
un-checkpointed inside the workflow.

We therefore reject executing runtime toolsets, while still allowing non-executing ones like
`ExternalToolset` whose tools are resolved outside the agent run and so need no durable wrapping.

Classification mirrors the engines' own wrapping: only the leaf types the wrappers durabilize
(`FunctionToolset`, `MCPToolset`) plus `DynamicToolset` (whose contents can't be inspected up front)
are rejected. A custom `AbstractToolset` leaf that executes I/O isn't recognized and passes through —
the same blind spot the constructor-time `dbosify`/`prefectify`/`temporalize` wrapping already has for
unknown leaf types.

The deprecated durable wrapper agents also check their agent's capabilities here at construction time, in
`reject_durable_unsupported_capabilities`, and the capabilities a run inside their workflow or flow adds, in
`reject_durable_unsupported_run_capabilities`, since they add no durability capability for one to refuse.
"""

from __future__ import annotations

from collections.abc import Collection, Iterable, Sequence
from typing import TYPE_CHECKING, Any, Literal, NoReturn

from ..capabilities.abstract import AbstractCapability, leaf_capabilities
from ..exceptions import UserError
from ..toolsets import AbstractToolset

if TYPE_CHECKING:
    from ..agent.abstract import AbstractAgent
    from ..capabilities import AgentCapability

RuntimeToolsetKind = Literal['function', 'mcp', 'dynamic']
"""A leaf toolset kind that a durable execution engine may need to reject when passed per-run."""


def cancellation_token_unsupported_error(engine: str) -> UserError:
    """The error raised when a same-process cancellation token meets a durable execution boundary."""
    return UserError(
        f'`cancellation_token` cannot be used with {engine} durable execution because it is a same-process '
        'handle and cannot cross the durable execution boundary. Cancel the durable workflow or flow instead.'
    )


def reject_cancellation_token(cancellation_token: object | None, *, engine: str) -> None:
    """Reject same-process cancellation tokens at a durable execution boundary."""
    if cancellation_token is not None:
        raise cancellation_token_unsupported_error(engine)


def reject_run_timeout(timeout: float | None, *, wrapper: str, capability: str) -> None:
    """Reject a run `timeout` on a deprecated durable wrapper agent, which has no replay-safe clock."""
    if timeout is not None:
        raise UserError(
            f'`timeout` is not supported by the deprecated `{wrapper}`. Use the `{capability}` capability, '
            "which keeps the run's deadline when the durable execution is replayed or recovered."
        )


def reject_ephemeral_run(*, wrapper: str, capability: str) -> NoReturn:
    """Reject `run_ephemeral` / `run_ephemeral_sync` on a deprecated durable wrapper agent."""
    raise UserError(
        f'`run_ephemeral()` is not supported by the deprecated `{wrapper}`. Use the `{capability}` capability '
        'on `Agent` instead.'
    )


def realtime_in_container_error(*, engine: str, container_noun: str, unit_noun: str) -> UserError:
    """The error raised when a realtime session, or the signaling for one, starts in a durable container's own code."""
    return UserError(
        f'Realtime sessions cannot run in {engine} {container_noun} code: a live provider connection cannot be '
        'recorded or replayed. That includes `answer_webrtc_offer()`, `create_client_secret()` and `hang_up()`, '
        f'which send provider requests. Use them outside the {container_noun}, or inside a durable {unit_noun}. '
        'See https://pydantic.dev/docs/ai/realtime/deployment/#durable-execution'
    )


def _durable_unsupported(capabilities: Iterable[AbstractCapability[Any]]) -> tuple[str, str] | None:
    """The name of the first leaf capability that cannot run durably, and why, or `None` when every leaf can."""
    for capability in capabilities:
        for leaf in leaf_capabilities(capability):
            reason = leaf._durable_unsupported_reason  # pyright: ignore[reportPrivateUsage]
            if reason is not None:
                return type(leaf).__name__, reason
    return None


def reject_durable_unsupported_capabilities(agent: AbstractAgent[Any, Any], *, wrapper: str) -> None:
    """Reject a capability that cannot run durably when a deprecated durable wrapper agent wraps `agent`.

    Such a capability refuses durable execution itself, but the wrapper adds no durability capability for it to see,
    and the capabilities of the agent it wraps are already bound, so the wrapper refuses them itself.
    """
    if unsupported := _durable_unsupported([agent.root_capability]):
        name, reason = unsupported
        raise UserError(
            f'`{name}` does not support durable execution, so the deprecated `{wrapper}` cannot wrap an agent that '
            f'uses it: {reason}. Use it on an agent that runs outside the durable workflow or flow.'
        )


def reject_durable_unsupported_run_capabilities(
    agent: AbstractAgent[Any, Any],
    capabilities: Sequence[AgentCapability[Any]] | None,
    *,
    wrapper: str,
    container_noun: str,
) -> None:
    """Reject a per-run capability that cannot run durably inside a deprecated wrapper agent's workflow or flow.

    The run binds it, and any capability an active `override(capabilities=...)` on the wrapped `agent` adds,
    against the wrapped agent, which has no durability capability for it to refuse. A capability function
    resolves only once the run starts, so it isn't checked.
    """
    from ..agent import Agent

    run_capabilities: list[AbstractCapability[Any]] = [
        *(capability for capability in capabilities or () if isinstance(capability, AbstractCapability)),
        *(agent._override_added_capabilities() if isinstance(agent, Agent) else ()),  # pyright: ignore[reportPrivateUsage]
    ]
    if unsupported := _durable_unsupported(run_capabilities):
        name, reason = unsupported
        raise UserError(
            f'`{name}` does not support durable execution, so it cannot be added to a run of the deprecated '
            f'`{wrapper}` inside a {container_noun}: {reason}. Use it on an agent that runs outside the {container_noun}.'
        )


def _runtime_toolset_kind(toolset: AbstractToolset[Any]) -> RuntimeToolsetKind | None:
    """Classify a leaf toolset for durable-execution runtime support, or `None` if it needs no wrapping."""
    from ..toolsets._dynamic import DynamicToolset
    from ..toolsets.function import FunctionToolset

    # A dynamic toolset resolves its inner toolset lazily per run/run step, so we can't tell ahead of
    # time whether it produces executing leaves that would need durable wrapping.
    if isinstance(toolset, DynamicToolset):
        return 'dynamic'
    if isinstance(toolset, FunctionToolset):
        return 'function'
    try:
        from ..mcp import MCPToolset
    except ImportError:  # pragma: no cover
        pass
    else:
        if isinstance(toolset, MCPToolset):
            return 'mcp'
    return None


def _all_tools_opt_out(toolset: AbstractToolset[Any], tool_config_key: str | None) -> bool:
    """Whether every tool of a `FunctionToolset` opts out of durable wrapping, so it needs no registration.

    A tool opts out with `False` under the engine's own `tool_config_key`, or, when that isn't set, as an async tool
    with `durable=False`.
    """
    from ..toolsets.function import FunctionToolset
    from ._toolset import opts_out_of_durable_unit

    assert isinstance(toolset, FunctionToolset)
    return bool(toolset.tools) and all(
        (tool_config_key is not None and (tool.metadata or {}).get(tool_config_key) is False)
        or (
            opts_out_of_durable_unit(tool.durable, tool.metadata, engine_key=tool_config_key)
            and tool.function_schema.is_async
        )
        for tool in toolset.tools.values()
    )


def _opt_out_hint(tool_config_key: str | None, rejected_kinds: Collection[RuntimeToolsetKind]) -> str:
    """How the tools of a rejected `FunctionToolset` can opt out of durable wrapping to be allowed at runtime.

    Only a `FunctionToolset` can opt out; an MCP or dynamic toolset's tools can't leave their durable unit.
    """
    if 'function' not in rejected_kinds:
        return ''
    engine_opt_out = (
        f' (or metadata={{{tool_config_key!r}: False}}, which takes precedence when set)'
        if tool_config_key is not None
        else ''
    )
    return (
        " Async tools that don't need durable wrapping can opt out with "
        f'durable=False{engine_opt_out} to be allowed at runtime.'
    )


def reject_unsupported_runtime_toolsets(
    toolsets: Sequence[AbstractToolset[Any]] | None,
    *,
    unsupported_kinds: frozenset[RuntimeToolsetKind],
    engine: str,
    tool_config_key: str | None = None,
) -> None:
    """Raise a `UserError` if any per-run toolset contains a leaf `engine` can't durably wrap at runtime.

    Args:
        toolsets: The toolsets passed to `run`/`run_sync`/`iter` for this run.
        unsupported_kinds: The leaf kinds this engine cannot handle when added per-run. Engines that run
            function tools inline (DBOS) omit `'function'`.
        engine: Human-readable engine name for the error message (e.g. `'DBOS'`).
        tool_config_key: Metadata key whose explicit `False` value opts async function tools out of wrapping. When
            it isn't set on a tool, the tool's `durable=False` opts it out instead.
    """
    if not toolsets:
        return

    bad_toolsets: dict[RuntimeToolsetKind, list[AbstractToolset[Any]]] = {}

    def collect(leaf: AbstractToolset[Any]) -> None:
        kind = _runtime_toolset_kind(leaf)
        if kind == 'function' and _all_tools_opt_out(leaf, tool_config_key):
            return
        if kind in unsupported_kinds:
            bad_toolsets.setdefault(kind, []).append(leaf)

    for toolset in toolsets:
        toolset.apply(collect)

    if not bad_toolsets:
        return

    offenders: list[str] = []
    for kind in sorted(bad_toolsets):
        for toolset in bad_toolsets[kind]:
            label = toolset.label
            if kind == 'mcp' and not toolset.id and label == repr(toolset):
                label = 'MCPToolset'
            offenders.append(label)
    offenders_text = ', '.join(offenders)
    opt_out = _opt_out_hint(tool_config_key, bad_toolsets.keys())
    raise UserError(
        f'{offenders_text} cannot be added at runtime with {engine}, because toolsets '
        'that execute their own tools or resolve dynamically must be registered for durable execution '
        'when the agent is constructed. Pass them to the agent constructor instead -- not to '
        '`run(toolsets=...)` or `override(toolsets=...)`, and not via a post-construction `@agent.toolset`. '
        'Non-executing toolsets like `ExternalToolset` can be passed at runtime.'
        f'{opt_out}'
    )
