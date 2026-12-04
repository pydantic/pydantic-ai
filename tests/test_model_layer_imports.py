"""Pins the model layer's imports from the agent layer above it.

The model layer (`models/`, `profiles/`, `providers/`) builds requests from its three inputs (messages, settings and
`ModelRequestParameters`) and is meant to be reusable outside an agent run, so it shouldn't depend on the agent layer.
These tests pin today's edges: a new one fails, and an allowlisted one that disappears has to be removed.

A unit test rather than a VCR test: it reads source files, there is no request to record.
"""

from __future__ import annotations

import ast
from pathlib import Path

import pydantic_ai

PACKAGE_ROOT = Path(pydantic_ai.__file__).parent

MODEL_LAYER = ('models', 'profiles', 'providers')
"""The packages that must not gain imports from the agent layer."""

AGENT_LAYER = ('agent', '_agent_graph', 'capabilities', 'toolsets', 'durable_exec', '_run_context')
"""The top-level modules and packages (with their submodules) that make up the agent layer."""

# Every `(importer, imported)` module pair the model layer has into the agent layer, whatever the kind of import
# (module-level, under `if TYPE_CHECKING:` or inside a function). Remove an entry when the import goes away.
ALLOWED_EDGES: frozenset[tuple[str, str]] = frozenset(
    {
        # `RunContext` is the type of the pass-through `run_context` parameter of `Model.request_stream` and friends
        # (module-level, except `models/_request_timeout.py`, where it is type-only). Only `models/concurrency.py` reads
        # anything off it: `run_context.agent`, for limiter bookkeeping.
        ('pydantic_ai.models', 'pydantic_ai._run_context'),
        ('pydantic_ai.models._batch_model', 'pydantic_ai._run_context'),
        ('pydantic_ai.models._continuation', 'pydantic_ai._run_context'),
        ('pydantic_ai.models._request_timeout', 'pydantic_ai._run_context'),
        ('pydantic_ai.models.anthropic', 'pydantic_ai._run_context'),
        ('pydantic_ai.models.bedrock', 'pydantic_ai._run_context'),
        ('pydantic_ai.models.cohere', 'pydantic_ai._run_context'),
        ('pydantic_ai.models.concurrency', 'pydantic_ai._run_context'),
        ('pydantic_ai.models.decision', 'pydantic_ai._run_context'),
        ('pydantic_ai.models.fallback', 'pydantic_ai._run_context'),
        ('pydantic_ai.models.function', 'pydantic_ai._run_context'),
        ('pydantic_ai.models.google', 'pydantic_ai._run_context'),
        ('pydantic_ai.models.google_interactions', 'pydantic_ai._run_context'),
        ('pydantic_ai.models.groq', 'pydantic_ai._run_context'),
        ('pydantic_ai.models.huggingface', 'pydantic_ai._run_context'),
        ('pydantic_ai.models.instrumented', 'pydantic_ai._run_context'),
        ('pydantic_ai.models.mcp_sampling', 'pydantic_ai._run_context'),
        ('pydantic_ai.models.mistral', 'pydantic_ai._run_context'),
        ('pydantic_ai.models.openai._chat_model', 'pydantic_ai._run_context'),
        ('pydantic_ai.models.openai._compaction', 'pydantic_ai._run_context'),
        ('pydantic_ai.models.openai._responses_model', 'pydantic_ai._run_context'),
        ('pydantic_ai.models.openrouter', 'pydantic_ai._run_context'),
        ('pydantic_ai.models.test', 'pydantic_ai._run_context'),
        ('pydantic_ai.models.wrapper', 'pydantic_ai._run_context'),
        ('pydantic_ai.models.xai', 'pydantic_ai._run_context'),
        # Type-only (`if TYPE_CHECKING:`): `models/__init__.py` names the agent type in annotations.
        ('pydantic_ai.models', 'pydantic_ai.agent.abstract'),
        # Provider capabilities that live in a model module (compaction, `XSearch`), next to the provider code they wrap.
        ('pydantic_ai.models.anthropic', 'pydantic_ai.capabilities.abstract'),
        ('pydantic_ai.models.openai._compaction', 'pydantic_ai.capabilities.abstract'),
        ('pydantic_ai.models.openai._compaction', 'pydantic_ai.capabilities.compaction'),
        ('pydantic_ai.models.openai._compaction', 'pydantic_ai.capabilities._native_compaction'),
        ('pydantic_ai.models.xai', 'pydantic_ai.capabilities.x_search'),
        # Tool search: the discovered-tool parsing is shared with the toolset that implements it (inline in
        # `models/openai/_responses_model.py`, module-level in `models/anthropic/_deferred_loading.py`).
        ('pydantic_ai.models.anthropic._deferred_loading', 'pydantic_ai.toolsets._tool_search'),
        ('pydantic_ai.models.openai._responses_model', 'pydantic_ai.toolsets._tool_search'),
        # Durable execution: the Responses model asks whether it runs inside a durable unit (module-level).
        ('pydantic_ai.models.openai._responses_model', 'pydantic_ai.durable_exec._operation_backend'),
    }
)


def _module_exists(module: str) -> bool:
    path = PACKAGE_ROOT.parent.joinpath(*module.split('.'))
    return path.with_suffix('.py').is_file() or path.joinpath('__init__.py').is_file()


def _is_agent_layer(module: str) -> bool:
    parts = module.split('.')
    return parts[0] == 'pydantic_ai' and len(parts) > 1 and parts[1] in AGENT_LAYER


def _agent_layer_edges() -> dict[tuple[str, str], list[str]]:
    """Map each `(importer, imported)` module pair to the `path:line` of its import statements."""
    edges: dict[tuple[str, str], list[str]] = {}
    for package in MODEL_LAYER:
        for path in sorted((PACKAGE_ROOT / package).rglob('*.py')):
            parts = list(path.relative_to(PACKAGE_ROOT.parent).with_suffix('').parts)
            is_package = parts[-1] == '__init__'
            if is_package:
                parts.pop()
            importer = '.'.join(parts)
            package_parts = parts if is_package else parts[:-1]
            for node in ast.walk(ast.parse(path.read_text(encoding='utf-8'))):
                if not isinstance(node, ast.Import | ast.ImportFrom):
                    continue
                if isinstance(node, ast.Import):
                    imported = [alias.name for alias in node.names]
                else:
                    base = package_parts[: len(package_parts) - (node.level - 1)] if node.level else []
                    source = '.'.join([*base, *([node.module] if node.module else [])]) if node.level else node.module
                    assert source is not None
                    # `from pkg import submodule` imports the submodule, `from module import name` the module.
                    imported = [
                        f'{source}.{alias.name}' if _module_exists(f'{source}.{alias.name}') else source
                        for alias in node.names
                    ]
                for module in imported:
                    if _is_agent_layer(module):
                        edges.setdefault((importer, module), []).append(
                            f'{path.relative_to(PACKAGE_ROOT)}:{node.lineno}'
                        )
    return edges


def test_model_layer_gains_no_new_imports_from_the_agent_layer() -> None:
    """A new import from the agent layer into the model layer fails; the allowlist above only shrinks."""
    new = [
        f'{importer} imports {imported} ({", ".join(locations)})'
        for (importer, imported), locations in _agent_layer_edges().items()
        if (importer, imported) not in ALLOWED_EDGES
    ]
    assert new == [], (
        'The model layer must not depend on the agent layer. Import from a lower layer instead, pass the value in '
        'through `ModelSettings` or `ModelRequestParameters`, or add a justified entry to `ALLOWED_EDGES`:\n'
        + '\n'.join(new)
    )


def test_every_allowed_model_layer_edge_still_exists() -> None:
    """An allowlist entry whose import is gone is stale: remove it, so the list only shrinks."""
    stale = sorted(ALLOWED_EDGES - _agent_layer_edges().keys())
    assert stale == [], f'These `ALLOWED_EDGES` entries no longer exist, remove them: {stale}'
