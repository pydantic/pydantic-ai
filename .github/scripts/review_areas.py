"""The review areas: one table for the area labeler, the path floor and, later, the area gate.

A pull request carries `area-review:<id>` for every area whose owner should sign off on it. The labeler adds the
labels, and nothing removes them. The path floor below is the part of the claim that needs no model.

One rule shapes every floor: an area owns its source, its own `docs/<area>/` subtree and its own `tests/<area>/`
subtrees, so a change to any of them puts the pull request in the area. Only directories that exist are listed. Where an
area's tests sit flat in `tests/` (MCP, UI adapters, Temporal helpers), the floor names those files.
"""

from __future__ import annotations

import re
from collections.abc import Iterable
from dataclasses import dataclass
from typing import Literal

LABEL_PREFIX = 'area-review:'
_SLIM = r'pydantic_ai_slim/pydantic_ai/'
_HARNESS = r'src/pydantic_ai_harness/pydantic_ai_harness/'


def label_for(area_id: str) -> str:
    """The label that puts a pull request in an area."""
    return f'{LABEL_PREFIX}{area_id}'


def _floor(pattern: str) -> re.Pattern[str]:
    """A path floor; `.` also matches a line feed, so a filename containing one can't step out of its area."""
    return re.compile(pattern, re.DOTALL)


@dataclass(frozen=True, kw_only=True)
class Area:
    """One review area."""

    id: str
    scope: str
    """One paragraph the labeler reads to decide whether a pull request touches the area."""
    doc: str
    """The area's agent doc, or a note when it has none yet."""
    floor: re.Pattern[str]
    """A changed file whose path or previous path fully matches this puts the pull request in the area."""


AREAS: tuple[Area, ...] = (
    Area(
        id='models-providers',
        scope=(
            'Model classes and provider adapters: how requests and responses map to each provider wire format, '
            'model profiles, providers and their clients, embeddings, image generation, batch APIs, fallback and '
            'model settings, and the known model names.'
        ),
        doc=(
            'pydantic_ai_slim/pydantic_ai/models/AGENTS.md, pydantic_ai_slim/pydantic_ai/providers/AGENTS.md, '
            'pydantic_ai_slim/pydantic_ai/profiles/AGENTS.md, pydantic_ai_slim/pydantic_ai/embeddings/AGENTS.md, '
            'pydantic_ai_slim/pydantic_ai/images/AGENTS.md, agent_docs/provider-adapters.md'
        ),
        floor=_floor(
            rf'{_SLIM}(models|providers|profiles|embeddings|images)/.*|{_SLIM}(_model_errors|_fallback|direct)\.py'
            r'|pydantic_ai_slim/pyproject\.toml|agent_docs/provider-adapters\.md'
            r'|docs/(models|api/models)/.*|docs/api/(embeddings|images|direct|profiles|providers)\.md'
            r'|docs/(embeddings|image-generation|batch)\.md'
            r'|tests/(models|providers|profiles|cassettes/test_embeddings|cassettes/test_images)/.*'
            r'|tests/(test_embeddings|test_embeddings_error_categories|test_images|test_direct)\.py'
        ),
    ),
    Area(
        id='message-history',
        scope=(
            'The message list and what is inside it: part types and history shape, voice and authority of '
            'instructions and system prompts, framing, prompt caching and what busts the cache, compaction, '
            'history processors, capability state shown to the model, and how history is rendered or replayed.'
        ),
        doc='agent_docs/message-history-and-caching.md',
        floor=_floor(
            rf'{_SLIM}(messages|framing|_framing|_canonical_system|_parts_manager|_instructions|_system_prompt'
            rf'|_history_processor|_history_mirroring|_cache_health|_appended_messages)\.py'
            rf'|{_SLIM}_compaction_[^/]*\.py'
            rf'|{_HARNESS}(compaction|cache_stability|warn_on_cache_busts|tool_output_limits)/.*'
        ),
    ),
    Area(
        id='agent-loop',
        scope=(
            'The agent run loop and its outputs: the agent graph, run and streaming, run context, retries, '
            'output modes and validation, deferred tool handling in the loop, exceptions, settings, usage limits '
            'and the public Agent API.'
        ),
        doc='none yet (pydantic_ai_slim/AGENTS.md covers it in part)',
        floor=_floor(
            rf'{_SLIM}(_agent_graph|run|result|_run_context|retries|output|_output|exceptions|settings|__init__)\.py'
            rf'|{_SLIM}agent/.*'
        ),
    ),
    Area(
        id='tools-mcp',
        scope=(
            'Tools, toolsets and MCP: tool definitions and schemas, JSON schema handling, the tool manager, '
            'toolset wrappers, MCP clients and servers, native (builtin) tools and the common tools.'
        ),
        doc='agent_docs/tools-and-mcp.md, pydantic_ai_slim/pydantic_ai/toolsets/AGENTS.md, native_tools/AGENTS.md',
        floor=_floor(
            rf'{_SLIM}(tools|tool_manager|mcp|_mcp|_mcp_apps|_mcp_compat|_function_schema|_tool_execution'
            rf'|_ssrf|_tool_search|_json_schema[^/]*)\.py'
            rf'|{_SLIM}(toolsets|native_tools|common_tools)/.*'
            r'|docs/mcp/.*|tests/(test_mcp|test_mcp_apps)\.py'
        ),
    ),
    Area(
        id='capabilities',
        scope=(
            'The capabilities framework: the capability base class and hooks, capability loading and specs, '
            'deferred capabilities, and the built-in capabilities that ship with the framework.'
        ),
        doc='pydantic_ai_slim/pydantic_ai/capabilities/AGENTS.md, agent_docs/capability-conformance.md',
        floor=_floor(
            rf'{_SLIM}(capabilities/.*|_capability_[^/]*\.py|_deferred_capabilities\.py)|docs/capabilities/.*'
        ),
    ),
    Area(
        id='durable-exec',
        scope=(
            'Durable execution: Temporal, DBOS, Prefect and Hatchet integrations, replay and determinism, '
            'durable human-in-the-loop, and anything whose behavior must survive a restart or a replay.'
        ),
        doc='pydantic_ai_slim/pydantic_ai/durable_exec/AGENTS.md',
        floor=_floor(
            rf'{_SLIM}(durable_exec/.*|_durable_replay\.py)|docs/durable_execution/.*'
            r'|docs/harness/(temporal|dbos|prefect)\.md|tests/durable_exec/.*'
            rf'|{_HARNESS}(_durable\.py|temporal/.*|dbos/.*|prefect/.*|absurd/.*|azure_durable_task/.*'
            r'|aws_lambda/.*|pgtask/.*|render/.*|sub_agents/_capability\.py|sub_agents/_toolset\.py)'
            r'|scripts/durable_exec_contract\.(json|py)|tests/temporal_utils\.py'
        ),
    ),
    Area(
        id='realtime',
        scope='Realtime and voice sessions: the realtime API, its transports, events and session handling.',
        doc='pydantic_ai_slim/pydantic_ai/realtime/AGENTS.md',
        floor=_floor(rf'{_SLIM}realtime/.*|docs/realtime/.*|tests/realtime/.*'),
    ),
    Area(
        id='ui-adapters',
        scope=(
            'UI adapters: AG-UI, Vercel AI and the web UI, how events and history cross the client/server '
            'boundary, and their round trips.'
        ),
        doc='pydantic_ai_slim/pydantic_ai/ui/AGENTS.md',
        floor=_floor(
            rf'{_SLIM}ui/.*|docs/ui/.*|tests/ui_roundtrip/.*'
            r'|tests/(test_vercel_ai|test_ag_ui|test_ui|test_ui_web|test_ui_tool_visibility)\.py'
        ),
    ),
    Area(
        id='instrumentation',
        scope=(
            'Instrumentation, usage and cost: OpenTelemetry spans and attributes, content controls, usage '
            'accounting, cost and price calculation, and Logfire integration.'
        ),
        doc='none yet',
        floor=_floor(
            rf'{_SLIM}(_instrumentation|_otel_messages|usage|_usage_attribution|_gateway_cost|_genai_prices|prices)\.py'
            rf'|{_SLIM}capabilities/instrumentation\.py'
            rf'|{_HARNESS}logfire/.*'
        ),
    ),
    Area(
        id='storage-memory',
        scope=(
            'Conversation and session storage: the conversation object and store, run conversation state, '
            'persisted step state, media stores, memory and conversation search.'
        ),
        doc='none yet',
        floor=_floor(
            rf'{_SLIM}(conversation|conversation_store|_run_conversation|_conversation_marks)\.py'
            rf'|{_HARNESS}(memory|conversation_store|conversation_search|step_persistence|media)/.*'
        ),
    ),
    Area(
        id='harness',
        scope=(
            'The harness package: sub-agents, guardrails, permissions, code mode, planning, browser and '
            'computer use, budgets, skills, repo context, integrations, sandboxes, workspaces, file system and '
            'shell. Compaction, memory, step persistence and the durable engines belong to other areas.'
        ),
        doc='src/pydantic_ai_harness/AGENTS.md, docs/harness/AGENTS.md',
        floor=_floor(
            rf'src/pydantic_ai_harness/.*|{_SLIM}(workspaces/.*|computer_use\.py)'
            r'|docs/harness/.*|tests/harness/.*'
        ),
    ),
    Area(
        id='pax',
        scope='Pax, the coding agent product: its CLI, runtime, plugins, web control UI and ACP server.',
        doc='src/pydantic_ai_pax/AGENTS.md',
        floor=_floor(r'src/(pydantic_ai_pax|pydantic_clai2)/.*|tests/pax/.*'),
    ),
    Area(
        id='evals-graph',
        scope='pydantic_evals and pydantic_graph: evaluators, datasets, reporting, graph nodes.',
        doc='agent_docs/evals.md, agent_docs/graph.md',
        floor=_floor(r'(pydantic_evals|pydantic_graph)/.*|docs/(evals|graph)/.*|tests/(evals|graph)/.*'),
    ),
    Area(
        id='ci-meta',
        scope=(
            'CI, bots and releases: GitHub workflows and scripts, agent instructions and threat model, '
            'packaging and release machinery, and repository configuration.'
        ),
        doc='.github/workflows/AGENTS.md',
        floor=_floor(
            r'\.github/.*|scripts/.*|THREAT_MODEL\.md|AGENTS\.md|CLAUDE\.md|Makefile|\.pre-commit-config\.yaml'
        ),
    ),
)

AREA_IDS = frozenset(area.id for area in AREAS)

# The ids of the areas that have a gate lane. A new lane adds its id here and its entry to `AREA_LANES`; pyright then
# checks every gate key, and a test checks that each id is an area in `AREAS`.
AreaId = Literal['durable-exec']


@dataclass(frozen=True, kw_only=True)
class AreaLane:
    """An area whose changes need a sign-off, enforced by the `area: <id>` status of PR Review Gates.

    `scripts/durable_exec_contract.py` decides what the only lane so far, `durable-exec`, covers and whether a
    sign-off covers its changes.
    """

    id: AreaId
    """Names the status, `area: <id>`, and must be the id of an area in `AREAS`.

    The lane doesn't read the `area-review:<id>` label: `durable-exec` is decided by `scripts/durable_exec_contract.py`.
    """


# One entry per lane. A lane adds the status `area: <id>`; it becomes enforced when a maintainer makes that status a
# required check. Adding or removing a lane also means changing the hardcoded `contexts` list in the
# pending step of the `area-statuses` job in `.github/workflows/pr-review-gates.yml`; its cleanup step reads that list
# from the step's output.
AREA_LANES: tuple[AreaLane, ...] = (AreaLane(id='durable-exec'),)


def floor_areas(paths: Iterable[str]) -> dict[str, str]:
    """Map each area a changed path puts a pull request in to the first such path, in table order."""
    found: dict[str, str] = {}
    for path in paths:
        if not path:
            continue
        for area in AREAS:
            if area.id not in found and area.floor.fullmatch(path):
                found[area.id] = path
    return {area.id: found[area.id] for area in AREAS if area.id in found}


def valid_claims(claims: Iterable[tuple[str, str]]) -> dict[str, str]:
    """The first evidence line for each claimed area id in the table. The model's other ids are discarded."""
    accepted: dict[str, str] = {}
    for area, evidence in claims:
        if area in AREA_IDS and area not in accepted:
            accepted[area] = evidence
    return accepted


def prompt_table() -> str:
    """The area table as the labeler's prompt shows it."""
    return '\n'.join(f'- `{area.id}`: {area.scope} Doc: {area.doc}.' for area in AREAS)
