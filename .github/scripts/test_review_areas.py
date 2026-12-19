"""The review area table and its path floor."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parent))

from review_areas import AREA_IDS, AREAS, floor_areas, label_for, valid_claims

EXPECTED = {
    'models-providers',
    'message-history',
    'agent-loop',
    'tools-mcp',
    'capabilities',
    'durable-exec',
    'realtime',
    'ui-adapters',
    'instrumentation',
    'storage-memory',
    'harness',
    'pax',
    'evals-graph',
    'ci-meta',
    'security-boundary',
}


def test_the_table_has_exactly_the_fifteen_areas() -> None:
    """The gate and the labeler read these ids, so the set is fixed."""
    assert AREA_IDS == EXPECTED and len(AREAS) == len(EXPECTED)
    assert all(label_for(area.id) == f'area-review:{area.id}' for area in AREAS)


@pytest.mark.parametrize(
    ('path', 'area'),
    [
        ('pydantic_ai_slim/pydantic_ai/models/openai/__init__.py', 'models-providers'),
        ('pydantic_ai_slim/pydantic_ai/messages.py', 'message-history'),
        ('pydantic_ai_slim/pydantic_ai/_agent_graph.py', 'agent-loop'),
        ('pydantic_ai_slim/pydantic_ai/toolsets/combined.py', 'tools-mcp'),
        ('pydantic_ai_slim/pydantic_ai/capabilities/hooks.py', 'capabilities'),
        ('pydantic_ai_slim/pydantic_ai/durable_exec/temporal/_agent.py', 'durable-exec'),
        ('pydantic_ai_slim/pydantic_ai/realtime/_utils.py', 'realtime'),
        ('pydantic_ai_slim/pydantic_ai/ui/vercel_ai/_adapter.py', 'ui-adapters'),
        ('pydantic_ai_slim/pydantic_ai/_instrumentation.py', 'instrumentation'),
        ('pydantic_ai_slim/pydantic_ai/conversation_store.py', 'storage-memory'),
        ('src/pydantic_ai_harness/pydantic_ai_harness/guardrails/x.py', 'harness'),
        ('src/pydantic_ai_pax/pydantic_ai_pax/cli/main.py', 'pax'),
        ('pydantic_graph/pydantic_graph/graph.py', 'evals-graph'),
        ('.github/workflows/ci.yml', 'ci-meta'),
        ('docs/models/openai.md', 'models-providers'),
        ('tests/providers/test_openai.py', 'models-providers'),
        ('pydantic_ai_slim/pydantic_ai/_model_errors.py', 'models-providers'),
        ('pydantic_ai_slim/pydantic_ai/_fallback.py', 'models-providers'),
        ('pydantic_ai_slim/pydantic_ai/direct.py', 'models-providers'),
        ('pydantic_ai_slim/pyproject.toml', 'models-providers'),
        ('agent_docs/provider-adapters.md', 'models-providers'),
        ('docs/api/models/openai.md', 'models-providers'),
        ('docs/api/embeddings.md', 'models-providers'),
        ('docs/api/images.md', 'models-providers'),
        ('docs/api/direct.md', 'models-providers'),
        ('docs/api/profiles.md', 'models-providers'),
        ('docs/api/providers.md', 'models-providers'),
        ('docs/embeddings.md', 'models-providers'),
        ('docs/image-generation.md', 'models-providers'),
        ('docs/batch.md', 'models-providers'),
        ('tests/test_embeddings.py', 'models-providers'),
        ('tests/test_embeddings_error_categories.py', 'models-providers'),
        ('tests/test_images.py', 'models-providers'),
        ('tests/test_direct.py', 'models-providers'),
        ('tests/cassettes/test_embeddings/x.yaml', 'models-providers'),
        ('tests/cassettes/test_images/x.yaml', 'models-providers'),
        ('docs/capabilities/overview.md', 'capabilities'),
        ('docs/mcp/client.md', 'tools-mcp'),
        ('docs/durable_execution/overview.md', 'durable-exec'),
        ('docs/harness/temporal.md', 'durable-exec'),
        ('tests/durable_exec/test_temporal.py', 'durable-exec'),
        ('tests/realtime/test_session.py', 'realtime'),
        ('docs/ui/overview.md', 'ui-adapters'),
        ('tests/ui_roundtrip/test_x.py', 'ui-adapters'),
        ('tests/harness/test_x.py', 'harness'),
        ('docs/harness/overview.md', 'harness'),
        ('tests/pax/test_x.py', 'pax'),
        ('docs/evals/index.md', 'evals-graph'),
        ('tests/graph/test_x.py', 'evals-graph'),
        ('pydantic_ai_slim/pydantic_ai/_ssrf.py', 'tools-mcp'),
        ('tests/test_mcp.py', 'tools-mcp'),
        ('tests/test_mcp_apps.py', 'tools-mcp'),
        ('tests/test_ag_ui.py', 'ui-adapters'),
        ('tests/test_vercel_ai.py', 'ui-adapters'),
        ('tests/test_ui_tool_visibility.py', 'ui-adapters'),
        ('tests/temporal_utils.py', 'durable-exec'),
    ],
)
def test_floor_areas_by_path(path: str, area: str) -> None:
    """Each area has a path the floor recognizes."""
    assert area in floor_areas([path])


def test_floor_matches_a_path_containing_a_line_feed() -> None:
    """A filename with a line feed stays in its area."""
    assert 'models-providers' in floor_areas(['pydantic_ai_slim/pydantic_ai/providers/a\nb.py'])


def test_floor_ignores_unrelated_and_empty_paths() -> None:
    """Docs and root files put a pull request in no area."""
    assert floor_areas(['README.md', 'docs/index.md', '']) == {}


def test_floor_gives_every_area_a_path_in_table_order() -> None:
    """Each area appears once, with the first path that matched."""
    found = floor_areas(['.github/x.yml', 'pydantic_evals/x.py', 'pydantic_ai_slim/pydantic_ai/messages.py'])
    assert list(found) == ['message-history', 'evals-graph', 'ci-meta']
    assert found['ci-meta'] == '.github/x.yml'


def test_valid_claims_keep_only_table_ids_and_the_first_evidence() -> None:
    """A model id must equal a table id exactly."""
    claims = [('nope', 'a'), ('pax', 'first'), ('pax', 'second'), ('area-review:pax', 'c'), ('', 'd')]
    assert valid_claims(claims) == {'pax': 'first'}


def test_security_boundary_has_no_path_floor() -> None:
    """Only the labeler claims it: a path can't say whether a change widens a boundary."""
    paths = ['THREAT_MODEL.md', 'pydantic_ai_slim/pydantic_ai/workspaces/local.py', 'src/pydantic_ai_pax/x.py', 'a']
    assert 'security-boundary' not in floor_areas(paths)
    assert valid_claims([('security-boundary', 'lets FileSystem write outside the workspace')]) == {
        'security-boundary': 'lets FileSystem write outside the workspace'
    }
