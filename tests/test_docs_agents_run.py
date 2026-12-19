"""Docs examples that build a module-level `Agent` must run it, or say why not; see `docs/AGENTS.md`."""

from __future__ import annotations as _annotations

import ast
from collections import Counter
from pathlib import Path

from pytest_examples import CodeExample

from .test_examples import find_filter_examples

AGENTS_NOT_RUN_ALLOWLIST: dict[str, int] = {
    'docs/agent.md': 3,
    'docs/build-coding-agent.md': 7,
    'docs/capabilities/caching.md': 2,
    'docs/capabilities/compaction.md': 3,
    'docs/capabilities/custom.md': 8,
    'docs/capabilities/file-understanding.md': 1,
    'docs/capabilities/handle-deferred-tool-calls.md': 2,
    'docs/capabilities/image-generation.md': 1,
    'docs/capabilities/instrumentation.md': 1,
    'docs/capabilities/mcp.md': 3,
    'docs/capabilities/model-fallback.md': 4,
    'docs/capabilities/on-demand.md': 9,
    'docs/capabilities/overview.md': 4,
    'docs/capabilities/prefix-tools.md': 1,
    'docs/capabilities/process-event-stream.md': 1,
    'docs/capabilities/process-history.md': 1,
    'docs/capabilities/resolve-model-id.md': 1,
    'docs/capabilities/retry-on-model-errors.md': 3,
    'docs/capabilities/select-model.md': 1,
    'docs/capabilities/thinking.md': 19,
    'docs/capabilities/thread-executor.md': 1,
    'docs/capabilities/tool-search.md': 2,
    'docs/capabilities/x-search.md': 1,
    'docs/cli.md': 1,
    'docs/deferred-tools.md': 1,
    'docs/durable_execution/dbos.md': 1,
    'docs/durable_execution/overview.md': 2,
    'docs/durable_execution/prefect.md': 1,
    'docs/durable_execution/temporal.md': 4,
    'docs/evals/how-to/metrics-attributes.md': 1,
    'docs/evals/online-evaluation.md': 2,
    'docs/harness/adaptive-reasoning.md': 2,
    'docs/harness/cdp-browser.md': 2,
    'docs/harness/compaction.md': 22,
    'docs/harness/firecrawl-search.md': 1,
    'docs/harness/keenable-search.md': 1,
    'docs/harness/peers.md': 1,
    'docs/harness/permissions.md': 1,
    'docs/harness/plan-mode.md': 1,
    'docs/harness/skills.md': 3,
    'docs/hooks.md': 5,
    'docs/logfire.md': 6,
    'docs/mcp/client.md': 7,
    'docs/mcp/overview.md': 1,
    'docs/message-history.md': 13,
    'docs/models/anthropic.md': 19,
    'docs/models/azure.md': 6,
    'docs/models/bedrock.md': 10,
    'docs/models/cerebras.md': 4,
    'docs/models/cohere.md': 5,
    'docs/models/compatible-apis.md': 21,
    'docs/models/crusoe.md': 4,
    'docs/models/decision.md': 1,
    'docs/models/deepseek.md': 5,
    'docs/models/github-copilot.md': 6,
    'docs/models/google-cloud.md': 7,
    'docs/models/google.md': 11,
    'docs/models/groq.md': 5,
    'docs/models/huggingface.md': 4,
    'docs/models/meta.md': 3,
    'docs/models/mistral.md': 4,
    'docs/models/moonshotai.md': 2,
    'docs/models/ollama.md': 4,
    'docs/models/openai-codex.md': 1,
    'docs/models/openai.md': 16,
    'docs/models/openrouter.md': 9,
    'docs/models/overview.md': 1,
    'docs/models/snowflake.md': 5,
    'docs/models/typesafe.md': 1,
    'docs/models/xai.md': 9,
    'docs/models/zai.md': 6,
    'docs/production.md': 2,
    'docs/realtime/elevenlabs.md': 1,
    'docs/realtime/tools.md': 2,
    'docs/retries.md': 11,
    'docs/timeouts.md': 1,
    'docs/tools-advanced.md': 10,
    'docs/tools.md': 2,
    'docs/toolsets.md': 2,
    'docs/ui/ag-ui.md': 9,
    'docs/ui/overview.md': 7,
    'docs/ui/vercel-ai.md': 5,
    'docs/workspace-custom.md': 2,
    'docs/workspace.md': 4,
    'pydantic_ai_slim/pydantic_ai/agent/__init__.py': 4,
    'pydantic_ai_slim/pydantic_ai/capabilities/_tool_search.py': 5,
    'pydantic_ai_slim/pydantic_ai/capabilities/batch_model_requests.py': 1,
    'pydantic_ai_slim/pydantic_ai/capabilities/compaction_threshold.py': 2,
    'pydantic_ai_slim/pydantic_ai/capabilities/deferred_tool_handler.py': 1,
    'pydantic_ai_slim/pydantic_ai/capabilities/include_return_schemas.py': 1,
    'pydantic_ai_slim/pydantic_ai/capabilities/local_workspace.py': 1,
    'pydantic_ai_slim/pydantic_ai/capabilities/model_fallback.py': 3,
    'pydantic_ai_slim/pydantic_ai/capabilities/native_compaction.py': 1,
    'pydantic_ai_slim/pydantic_ai/capabilities/prefix_tools.py': 1,
    'pydantic_ai_slim/pydantic_ai/capabilities/prepare_tools.py': 2,
    'pydantic_ai_slim/pydantic_ai/capabilities/retry_on_model_errors.py': 1,
    'pydantic_ai_slim/pydantic_ai/capabilities/set_tool_metadata.py': 1,
    'pydantic_ai_slim/pydantic_ai/capabilities/thread_executor.py': 1,
    'pydantic_ai_slim/pydantic_ai/models/concurrency.py': 1,
    'pydantic_ai_slim/pydantic_ai/models/google_decisions.py': 1,
    'pydantic_ai_slim/pydantic_ai/models/openai_decisions.py': 1,
    'pydantic_ai_slim/pydantic_ai/models/openrouter_decisions.py': 1,
    'pydantic_ai_slim/pydantic_ai/models/system_one.py': 1,
    'pydantic_ai_slim/pydantic_ai/models/typesafe.py': 1,
    'pydantic_ai_slim/pydantic_ai/providers/anthropic.py': 1,
    'pydantic_ai_slim/pydantic_ai/tools.py': 3,
    'pydantic_evals/pydantic_evals/online_capability.py': 1,
}
"""How many module-level agents each page's examples build without running them or saying `run_agent="skip - <reason>"`.

These counts may only shrink: a page can't gain a new unrun agent, and fixing one means lowering its count here, down
to removing the page.
Agent-facing `docs/harness/` pages go first, since agents copy what they read. `.agents/skills` pages are not
collected by `find_filter_examples()`, so this check does not cover them.
"""

_RUN_METHODS = frozenset(
    {
        'run',
        'run_sync',
        'run_stream',
        'run_stream_sync',
        'run_stream_events',
        'iter',
        'realtime',
        'to_cli',
        'to_cli_sync',
        'to_web',
    }
)


def _is_agent_call(node: ast.expr) -> bool:
    """Whether `node` is `Agent(...)`, `Agent[...](...)` or `<module>.Agent(...)`."""
    if not isinstance(node, ast.Call):
        return False
    func = node.func
    if isinstance(func, ast.Subscript):
        func = func.value
    return (isinstance(func, ast.Name) and func.id == 'Agent') or (
        isinstance(func, ast.Attribute) and func.attr == 'Agent'
    )


def _agents_built_but_not_run(source: str, run_last: str = '') -> list[str]:
    """Names of module-level agents in `source` that are never run, iterated or served, once for each agent built.

    A run counts for the agent its variable holds when it runs. A top-level call runs the latest agent assigned
    before it; a call inside a function or class, and `run_last` (what the fence's `run_agent` runs after the
    example), run the last one. So an agent whose variable is assigned again before any run is left unrun.
    """
    tree = ast.parse(source)
    end = len(tree.body)
    built: list[tuple[str, int]] = []
    runs: list[tuple[str, int]] = [(run_last, end)] if run_last else []
    for index, node in enumerate(tree.body):
        if isinstance(node, (ast.Assign, ast.AnnAssign)) and node.value is not None and _is_agent_call(node.value):
            targets = node.targets if isinstance(node, ast.Assign) else [node.target]
            built.extend((target.id, index) for target in targets if isinstance(target, ast.Name))
        deferred = isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef))
        # Only a call runs the agent: `print(agent.run_sync)` names the method without assembling anything.
        runs.extend(
            (call.func.value.id, end if deferred else index)
            for call in ast.walk(node)
            if isinstance(call, ast.Call)
            and isinstance(call.func, ast.Attribute)
            and call.func.attr in _RUN_METHODS
            and isinstance(call.func.value, ast.Name)
        )
    ran = {
        max((i for i, (built_name, at) in enumerate(built) if built_name == name and at < position), default=-1)
        for name, position in runs
    }
    return [name for i, (name, _) in enumerate(built) if i not in ran]


def _agents_left_unrun(source: str, run_agent: str) -> list[str]:
    """The module-level agents in `source` that neither run nor are run by the fence's `run_agent` setting.

    `run_agent="skip - <reason>"` opts the whole example out; a bare `skip` without a reason does not. A variable
    name runs that one agent, so any other agent the example builds still has to run.
    """
    if run_agent.startswith('skip - ') and run_agent.removeprefix('skip - ').strip():
        return []
    # The example runner skips any setting that starts with `skip`, so such a setting never runs a same-named agent.
    return _agents_built_but_not_run(source, '' if run_agent.startswith('skip') else run_agent)


def _allowlist_violations(found: list[tuple[str, int, str]], allowlist: dict[str, int]) -> tuple[list[str], list[str]]:
    """The unrun agents on pages over their allowed count, and the pages now under it, as the fixes to make."""
    counts = Counter(page for page, _, _ in found)
    offenders = [f'{page}:{line} ({name})' for page, line, name in found if counts[page] > allowlist.get(page, 0)]
    stale = [f"'{page}': {counts[page]}," for page, allowed in sorted(allowlist.items()) if counts[page] < allowed]
    return offenders, stale


def test_agents_left_unrun():
    """No cassette is needed: this only parses example source and reads a fence setting, so no provider request can reach it."""
    two = 'router = Agent("test")\ndelegate = Agent("test")'
    assert _agents_left_unrun(two, '') == ['router', 'delegate']
    assert _agents_left_unrun(two, 'router') == ['delegate']
    assert _agents_left_unrun(two, 'skip - needs a real sandbox') == []
    assert _agents_left_unrun(two, 'skip') == ['router', 'delegate']
    assert _agents_left_unrun(two, 'skip - ') == ['router', 'delegate']
    # The example runner skips any value starting with `skip`, so only the documented form may opt out here.
    assert _agents_left_unrun(two, 'skip_agent') == ['router', 'delegate']
    assert _agents_left_unrun(two, 'skip: needs a real sandbox') == ['router', 'delegate']
    # A malformed skip names no agent to run, even one with the same name.
    assert _agents_left_unrun('skip_agent = Agent("test")', 'skip_agent') == ['skip_agent']


def test_allowlist_violations():
    """No cassette is needed: this only compares counts, and no provider request can reach it."""
    found = [('docs/a.md', 3, 'agent'), ('docs/a.md', 9, 'other'), ('docs/b.md', 5, 'agent')]
    assert _allowlist_violations(found, {'docs/a.md': 2, 'docs/b.md': 1}) == ([], [])
    # A new page, or a listed page over its count, names every unrun agent on it.
    assert _allowlist_violations(found, {'docs/a.md': 2}) == (['docs/b.md:5 (agent)'], [])
    assert _allowlist_violations(found, {'docs/a.md': 1, 'docs/b.md': 1}) == (
        ['docs/a.md:3 (agent)', 'docs/a.md:9 (other)'],
        [],
    )
    # A page under its count asks for the lower count, and one with none left for its removal.
    assert _allowlist_violations(found, {'docs/a.md': 3, 'docs/b.md': 1, 'docs/c.md': 1}) == (
        [],
        ["'docs/a.md': 2,", "'docs/c.md': 0,"],
    )


def test_agents_built_but_not_run():
    """No cassette is needed: the helper only parses example source with `ast`, and no provider request can reach it.

    The cases pin forms the docs may not contain today, like `pydantic_ai.Agent(...)` and an annotated assignment.
    """
    assert _agents_built_but_not_run('agent = Agent("test")\nagent.run_sync("hi")') == []
    assert _agents_built_but_not_run('agent = Agent("test")') == ['agent']
    assert _agents_built_but_not_run('agent = Agent("test")\nasync def main():\n    await agent.run("hi")') == []
    assert (
        _agents_built_but_not_run('agent = Agent("test")\nasync def main():\n    async with agent.iter("hi") as r: ...')
        == []
    )
    assert _agents_built_but_not_run('agent = Agent("test")\nagent.to_cli_sync()') == []
    assert _agents_built_but_not_run('agent = Agent("test")\nprint(agent.run_sync)') == ['agent']
    assert _agents_built_but_not_run('agent = Agent("test")\nsession = agent.realtime("openai:gpt-realtime")') == []
    assert _agents_built_but_not_run('async def main():\n    agent = Agent("test")\n    await agent.run("hi")') == []
    assert _agents_built_but_not_run('import pydantic_ai\nagent = pydantic_ai.Agent("test")') == ['agent']
    assert _agents_built_but_not_run('agent: Agent[None, str] = Agent[None, str]("test")') == ['agent']
    assert _agents_built_but_not_run('other = Agent("test")\nagent = Agent("test")\nagent.run_sync("hi")') == ['other']
    # A run counts for the agent the variable holds at that point, so one assigned over before it runs is unrun.
    rebound = 'agent = Agent("a")\nagent = Agent("b")\n'
    assert _agents_built_but_not_run(rebound + 'agent.run_sync("hi")') == ['agent']
    assert _agents_built_but_not_run(rebound, run_last='agent') == ['agent']
    run_each = 'agent = Agent("a")\nagent.run_sync("hi")\nagent = Agent("b")\nagent.run_sync("hi")'
    assert _agents_built_but_not_run(run_each) == []
    assert _agents_built_but_not_run(rebound + 'async def main():\n    await agent.run("hi")') == ['agent']
    # A run before any assignment runs nothing the example built.
    assert _agents_built_but_not_run('agent.run_sync("hi")\nagent = Agent("a")') == ['agent']


def test_examples_that_build_an_agent_run_it():
    """Docs examples that build a module-level `Agent` must run it or say why not.

    An agent that is only constructed never assembles its toolsets and capabilities, so conflicts
    that a run would hit go unnoticed. Add `run_agent="<variable>"` to the fence, or
    `run_agent="skip - <reason>"` when the agent can't run here.

    It checks the examples `find_filter_examples()` collects, so it doesn't see `.agents/skills` pages or the
    `docs/harness/` pages missing from `RUNNABLE_HARNESS_PAGES`, which aren't run at all yet.
    """
    found: list[tuple[str, int, str]] = []
    for param in find_filter_examples():
        ex = param.values[0]
        assert isinstance(ex, CodeExample)
        settings = ex.prefix_settings()
        if settings.get('test', '').startswith('skip'):
            continue
        try:
            names = _agents_left_unrun(ex.source, settings.get('run_agent', ''))
        except SyntaxError:  # pragma: no cover
            continue
        if not names:
            continue
        # Some runs collect paths relative to the working directory, the repository root.
        page = ex.path.absolute().relative_to(Path(__file__).parent.parent.absolute()).as_posix()
        found.extend((page, ex.start_line, name) for name in names)

    offenders, stale = _allowlist_violations(found, AGENTS_NOT_RUN_ALLOWLIST)
    assert not offenders, (
        'These examples build an `Agent` without running it. Add `run_agent="<variable>"` to the fence, or '
        '`run_agent="skip - <reason>"` with a reason:\n' + '\n'.join(offenders)
    )
    assert not stale, (
        'These pages have fewer unrun agents than `AGENTS_NOT_RUN_ALLOWLIST` allows, so lower their counts '
        '(and remove a page at 0):\n' + '\n'.join(stale)
    )
