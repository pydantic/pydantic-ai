"""Every skipped docs example has to say why.

`tests/test_examples.py` runs the Python examples in `docs/` with mocked models, so an example that
raises at import or at run time fails CI. `test="skip"` opts a fence out of that, and an opt-out
nobody can read is one nobody can review: it gets copied from a neighbouring fence and nothing fails
when it is wrong.

So a skipped fence carries its reason, either inline or in a comment immediately above it:

    ```python {test="skip - needs a ChatGPT sign-in"}

    <!-- test="skip": run_acp_stdio_sync blocks waiting for an ACP client on stdin -->
    ```python {test="skip"}

As in `tests/test_examples.py`, any `test` value starting with `skip` skips the example.

The skips that predate this rule are allowed by `UNEXPLAINED`, per page, with a count. That list may
only shrink: `test_allowlist_has_no_slack` fails if a page has fewer unexplained skips than its
entry, so the number has to come down with the work rather than leaving slack for new ones.

A page that arrives with skips while this is in review shows up as a failure here, because the list
is a snapshot. Lower an entry when you add a reason, and add one only for a page that already had
unexplained skips; never raise an entry to make a new skip pass.
"""

from __future__ import annotations

import re
from pathlib import Path

import pytest

ROOT = Path(__file__).parent.parent
DOCS = ROOT / 'docs'

FENCE = re.compile(
    r'^(?:[ \t]*<!--[ \t]*test="skip":(?P<reason>[^\n]*?)-->[ \t]*\n)?'
    r'[ \t]*```[ \t]*(?P<attrs>(?:py|\{\.py)[^\n]*)$',
    re.MULTILINE,
)
"""A Python fence, with the reason comment above it if there is one.

The language is anything `pytest-examples` collects, not just ```python. It takes a fence whose
prefix `startswith(('py', '{.py'))` (`find_examples.py`), so ```py, ```python and the ```{.py ...}
form all run, and ```py alone carries 103 of the fences in `docs/`. Matching only ```python left 36
unexplained skips invisible and let a new one evade the ratchet by changing its tag.

Both parts allow leading whitespace: `tests/test_examples.py` selects indented fences too, the form
inside `=== "..."` tabs and `!!!` admonitions, and anchoring at column zero would make those
invisible here.
"""

SKIP = re.compile(r'\btest="skip(?:[ \t]*-[ \t]*(?P<inline>[^"]*))?[^"]*"')
"""A `test` value the runner skips (any value starting with `skip`), with its `skip - <reason>`."""

UNEXPLAINED: dict[str, int] = {
    'durable_execution/temporal.md': 20,
    'mcp/client.md': 16,
    'models/anthropic.md': 16,
    'input.md': 13,
    'models/google.md': 9,
    'harness/skills.md': 8,
    'models/bedrock.md': 8,
    'models/openai.md': 8,
    'durable_execution/dbos.md': 7,
    'native-tools.md': 7,
    'graph.md': 6,
    'durable_execution/prefect.md': 5,
    'models/cloudflare.md': 5,
    'models/google-cloud.md': 5,
    'capabilities/custom.md': 4,
    'cli.md': 4,
    'common-tools.md': 4,
    'durable_execution/hatchet.md': 4,
    'gateway.md': 4,
    'harness/keenable-search.md': 4,
    'index.md': 4,
    'models/overview.md': 4,
    'capabilities/handle-deferred-tool-calls.md': 3,
    'capabilities/overview.md': 3,
    'evals/evaluators/framework-integrations.md': 3,
    'harness/code-mode.md': 3,
    'harness/pixeltable.md': 3,
    'harness/subagents.md': 3,
    'logfire.md': 3,
    'message-history.md': 3,
    'toolsets.md': 3,
    'agent.md': 2,
    'capabilities/compaction.md': 2,
    'capabilities/model-fallback.md': 2,
    'capabilities/prefix-tools.md': 2,
    'durable_execution/airflow.md': 2,
    'durable_execution/overview.md': 2,
    'evals/evaluators/report-evaluators.md': 2,
    'evals/examples/simple-validation.md': 2,
    'evals/how-to/dataset-management.md': 2,
    'harness/absurd.md': 2,
    'harness/aws-lambda.md': 2,
    'harness/bubblewrap-sandbox.md': 2,
    'harness/cdp-browser.md': 2,
    'harness/computer-use.md': 2,
    'harness/opensandbox-sandbox.md': 2,
    'harness/peers.md': 2,
    'harness/pgtask.md': 2,
    'harness/plan-mode.md': 2,
    'harness/repo-context.md': 2,
    'harness/smart-search.md': 2,
    'harness/timers.md': 2,
    'models/openrouter.md': 2,
    'realtime/overview.md': 2,
    'third-party-tools.md': 2,
    'tools-advanced.md': 2,
    'troubleshooting.md': 2,
    'workspace-custom.md': 2,
    'workspace.md': 2,
    'agent-spec.md': 1,
    'capabilities/instrumentation.md': 1,
    'capabilities/mcp.md': 1,
    'capabilities/on-demand.md': 1,
    'capabilities/thread-executor.md': 1,
    'capabilities/web-fetch.md': 1,
    'capabilities/web-search.md': 1,
    'capabilities/x-search.md': 1,
    'comparisons/vs-livekit.md': 1,
    'durable_execution/backends.md': 1,
    'durable_execution/restate.md': 1,
    'embeddings.md': 1,
    'evals/evaluators/llm-judge.md': 1,
    'evals/how-to/concurrency.md': 1,
    'evals/how-to/logfire-integration.md': 1,
    'extensibility.md': 1,
    'harness/acp.md': 1,
    'harness/ask-user.md': 1,
    'harness/boxd-sandbox.md': 1,
    'harness/compaction.md': 1,
    'harness/daytona-sandbox.md': 1,
    'harness/detect-loops.md': 1,
    'harness/dynamic-workflow.md': 1,
    'harness/guardrails.md': 1,
    'harness/index.md': 1,
    'harness/modal-sandbox.md': 1,
    'harness/permissions.md': 1,
    'harness/playwright.md': 1,
    'harness/ssh-workspace.md': 1,
    'hooks.md': 1,
    'mcp/overview.md': 1,
    'models/compatible-apis.md': 1,
    'models/deepseek.md': 1,
    'models/github-copilot.md': 1,
    'models/huggingface.md': 1,
    'persistence.md': 1,
    'production.md': 1,
    'realtime/azure.md': 1,
    'ui/overview.md': 1,
    'ui/vercel-ai.md': 1,
}
"""Pages with `test="skip"` fences that predate the reason rule, with how many each still has.

Only shrink these. A new skip on any page needs a reason instead: inline `skip - <reason>`, or a
comment above the fence.
"""


def _unexplained_skips(path: Path) -> list[int]:
    """The 1-based line numbers of `test="skip"` fences on this page with no reason."""
    text = path.read_text(encoding='utf-8', errors='replace')
    lines: list[int] = []
    for match in FENCE.finditer(text):
        skip = SKIP.search(match.group('attrs'))
        # `test="skipped"` or an empty `skip - ` or `test="skip":` comment is not a reason.
        if skip and not (skip.group('inline') or '').strip() and not (match.group('reason') or '').strip():
            lines.append(text.count('\n', 0, match.start('attrs')) + 1)
    return lines


DOC_PAGES = sorted(DOCS.rglob('*.md'))


@pytest.mark.parametrize('page', DOC_PAGES, ids=lambda p: p.relative_to(DOCS).as_posix())
def test_skips_say_why(page: Path) -> None:
    # as_posix, not str: UNEXPLAINED's keys use `/`, and str() would give `\` on Windows and match nothing.
    rel = page.relative_to(DOCS).as_posix()
    allowed = UNEXPLAINED.get(rel, 0)
    found = _unexplained_skips(page)
    assert len(found) <= allowed, (
        f'{rel} has {len(found)} `test="skip"` fences with no reason, at line(s) '
        f'{", ".join(str(line) for line in found)}, but only {allowed} are allowed.\n'
        'Say why the example cannot run, inline or in a comment immediately above the fence, for example:\n'
        '    ```python {test="skip - needs a Temporal worker"}\n'
        '    <!-- test="skip": needs a Temporal worker, which the docs test job does not run -->\n'
        'If the example can run, drop `test="skip"` instead. See tests/test_docs_skip_reasons.py.'
    )


@pytest.mark.parametrize('rel', sorted(UNEXPLAINED), ids=str)
def test_allowlist_has_no_slack(rel: str) -> None:
    """The allowance has to equal the real count, in both directions.

    An allowance above the real count is room for a new unexplained skip to slip in, so it has to come
    down. An allowance below it means the page gained one, which `test_skips_say_why` also catches;
    this check fails too, and says to add a reason rather than to raise the number.
    """
    page = DOCS / rel
    assert page.exists(), f'{rel} is in UNEXPLAINED but does not exist; remove the entry.'
    found = len(_unexplained_skips(page))
    allowed = UNEXPLAINED[rel]
    # One assert, so the message branches without leaving a statement that a green run never reaches.
    # The gained case must never advise raising the number: that is the edit this check exists to prevent.
    assert found == allowed, (
        f'{rel} has gained an unexplained `test="skip"`: {found} now, {allowed} allowed. Give the new one '
        'a reason (inline `skip - <reason>` or a comment above the fence), or drop its `test="skip"`. '
        'Do not raise the number in UNEXPLAINED, which is what this check is here to stop.'
        if found > allowed
        else f'{rel} is down to {found} unexplained `test="skip"` fences but UNEXPLAINED still says {allowed}. '
        + ('Remove its entry.' if found == 0 else f'Lower it to {found}.')
        + ' Leaving the higher number is room for a new skip to slip in.'
    )
