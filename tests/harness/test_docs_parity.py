"""Keep the README honest about what ships.

Every capability package must document itself with a `README.md` and be linked
from `src/pydantic_ai_harness/README.md`. A capability cannot land without showing up in
the docs, so the capability tables cannot silently fall behind the
code. This is the mechanical half of docs parity; the semantic half (does the
prose match the code as written) is a review-time concern, not a unit test.
"""

from __future__ import annotations

import re
from pathlib import Path

import pytest

from tests.docs_model_aliases import resolve_model_aliases

_ROOT = Path(__file__).parents[2] / 'src' / 'pydantic_ai_harness'
_PACKAGE = _ROOT / 'pydantic_ai_harness'

# The `experimental` package is a namespace/warning shim, not a capability, so it
# has no standalone README and is not listed in the top-level tables.
_NAMESPACE_PACKAGES = {_PACKAGE / 'experimental'}


def _is_deprecation_shim(package: Path) -> bool:
    """A package left at a moved or renamed capability's old path re-exports it and warns.

    Such shims carry no docs of their own, so they are excluded from the capability tables.
    """
    source = (package / '__init__.py').read_text(encoding='utf-8')
    return 'warn_moved(' in source or 'warn_module_renamed(' in source


# Packages that are supporting infrastructure rather than capabilities, kept out of the README
# capability tables per review. `media` exports the content-addressed stores Step Persistence
# uses; its docs page and README are framed as Step Persistence supporting infrastructure, not
# as a capability (https://github.com/pydantic/pydantic-ai-harness/issues/625). `conversation_store` exports
# backends of core's `ConversationStore`, documented the same way.
_NOT_A_CAPABILITY = frozenset({'conversation_store', 'media'})


def _capability_packages() -> list[Path]:
    """Directories that are importable packages and represent a capability's public surface."""
    candidates: list[Path] = []
    for parent in (_PACKAGE, _PACKAGE / 'experimental'):
        for child in sorted(parent.iterdir()):
            if not child.is_dir() or child.name.startswith(('_', '.')):
                continue
            # A non-package dir under the capability roots does not occur in a clean tree, so this guard stays uncovered.
            if not (child / '__init__.py').exists():  # pragma: no cover
                continue
            if child.name in _NOT_A_CAPABILITY or child in _NAMESPACE_PACKAGES or _is_deprecation_shim(child):
                continue
            candidates.append(child)
    return candidates


_CAPABILITY_PACKAGES = _capability_packages()


def test_capability_packages_discovered() -> None:
    # Guard against the discovery silently finding nothing (e.g. a moved package root),
    # which would make the parametrized checks below vacuously pass.
    assert len(_CAPABILITY_PACKAGES) >= 10


@pytest.mark.parametrize('package', _CAPABILITY_PACKAGES, ids=lambda p: str(p.relative_to(_ROOT)))
def test_capability_has_readme(package: Path) -> None:
    readme = package / 'README.md'
    assert readme.exists(), (
        f'{package.relative_to(_ROOT)} is an importable capability package but has no README.md. '
        'Add one (start from an existing capability README) so its public surface is documented.'
    )


@pytest.mark.parametrize('package', _CAPABILITY_PACKAGES, ids=lambda p: str(p.relative_to(_ROOT)))
def test_capability_linked_from_top_readme(package: Path) -> None:
    top_readme = (_ROOT / 'README.md').read_text(encoding='utf-8')
    link_target = f'{package.relative_to(_ROOT).as_posix()}/'
    # Require an actual Markdown link to the package, not just the path appearing
    # anywhere (prose or an unrelated URL would otherwise satisfy the check).
    linked = any(t.startswith(link_target) for t in _markdown_link_targets(top_readme))
    assert linked, (
        f'{package.relative_to(_ROOT)} is not linked from src/pydantic_ai_harness/README.md. '
        f'Add a row for it (linking `{link_target}`) to the matching category table under "Capabilities" '
        'so the README stays in step with the code.'
    )


# --- Unified-docs page checks (docs/harness/*.md) ---------------------------
#
# The flat pages under `docs/harness/` render on the unified site. These mechanical
# checks encode the capability-authoring rules agreed in the 2026-07-10 team
# sync: purpose-first leads, a source link on every page, names that match the
# capability, and no leftover "experimental" framing on graduated capabilities.
# ACP is the one page that stays experimental.

_DOCS_DIR = _ROOT / '../../docs/harness'
# `media.md` and `conversation-store.md` document storage plumbing (see `_NOT_A_CAPABILITY` above),
# `gh-aw.md` walks through the gh-aw engine definition under `gh-aw/`, and `integrations.md` is the overview of the
# integration capabilities, so the capability-page checks do not apply
# to them. `AGENTS.md` (and its `CLAUDE.md` link) holds the directory's agent instructions.
_NON_CAPABILITY_PAGES = {
    'AGENTS.md',
    'CLAUDE.md',
    'conversation-store.md',
    'pax.md',
    'examples.md',
    'gh-aw.md',
    'index.md',
    'integrations.md',
    'media.md',
    'mutation-testing.md',
}
_ACP_PAGE = 'acp.md'

_SOURCE_LINK = 'github.com/pydantic/pydantic-ai/tree/main/src/pydantic_ai_harness/pydantic_ai_harness/'
# Framing that must not appear on a graduated (non-ACP) capability page.
_EXPERIMENTAL_MARKERS = ('HarnessExperimentalWarning', 'removed in any release', '!!! warning "Experimental')
# Lifecycle hook names must not lead a page -- mechanism goes below the purpose.
_LEAD_HOOK_NAMES = ('before_model_request', 'after_model_request', 'before_tool_execute', 'after_tool_execute')
# ClassName-style headings are a smell, except where the class name IS the name.
_ALLOWED_CLASSNAME_HEADINGS = {
    'AgentCore',
    'BoxLite',
    'FileSystem',
    'GitHub',
    'Linear',
    'LocalStack',
    'Notion',
    'OpenSandbox',
    'PostHog',
    'StackOne',
}
_FORBIDDEN_HEADINGS = {'overflow', 'authoring', 'overflow capability', 'compaction capabilities'}


def _capability_doc_pages() -> list[Path]:
    return [p for p in sorted(_DOCS_DIR.glob('*.md')) if p.name not in _NON_CAPABILITY_PAGES]


_CAPABILITY_DOC_PAGES = _capability_doc_pages()

# Each capability doc page maps to its source module (for the source-link check)
# and its expected H1 (for the heading check). Keeping this explicit makes the
# checks page-specific: a page that links the wrong module, or carries a generic
# or empty heading, fails instead of passing on a substring match.
_CAPABILITY_PAGE_META = {
    'adaptive-reasoning.md': ('adaptive_reasoning', 'Adaptive Reasoning'),
    'advisor.md': ('advisor', 'Advisor'),
    'ask-user.md': ('ask_user', 'Ask User'),
    'deny-unanswered.md': ('deny_unanswered', 'Deny Unanswered'),
    'aws-lambda.md': ('aws_lambda', 'AWS Lambda Durability'),
    'absurd.md': ('absurd', 'Absurd Durability'),
    'pgtask.md': ('pgtask', 'pgtask Durability'),
    'azure-durable-task.md': ('azure_durable_task', 'Azure Durable Task'),
    'background-tools.md': ('background_tools', 'Background Tools'),
    'code-mode.md': ('code_mode', 'Code Mode'),
    'ipython-code-mode.md': ('ipython_code_mode', 'IPython Code Mode'),
    'coder.md': ('coder', 'Coder'),
    'skills.md': ('skills', 'Skills'),
    'filesystem.md': ('file_system', 'FileSystem'),
    'shell.md': ('shell', 'Shell'),
    'agent-control.md': ('logfire', 'Agent Control'),
    'announce-working-directory.md': ('announce_working_directory', 'Announce Working Directory'),
    'smart-search.md': ('smart_search', 'Smart Search'),
    'managed-prompt.md': ('logfire', 'Managed Prompt'),
    'memory.md': ('memory', 'Memory'),
    'pixeltable.md': ('pixeltable', 'Pixeltable'),
    'modal-sandbox.md': ('modal_sandbox', 'Modal Sandbox'),
    'docker-container.md': ('docker_container', 'Docker Container'),
    'opensandbox-sandbox.md': ('opensandbox_sandbox', 'OpenSandbox'),
    'e2b-sandbox.md': ('e2b_sandbox', 'E2B Sandbox'),
    'kubernetes-sandbox.md': ('kubernetes_sandbox', 'Kubernetes Sandbox'),
    'render-sandbox.md': ('render_sandbox', 'Render Sandbox'),
    'sprites-sandbox.md': ('sprites_sandbox', 'Sprites Sandbox'),
    'model-router.md': ('model_router', 'Model Router'),
    'daytona-sandbox.md': ('daytona_sandbox', 'Daytona Sandbox'),
    'boxd-sandbox.md': ('boxd_sandbox', 'boxd Sandbox'),
    'bedrock-agentcore-sandbox.md': ('bedrock_agentcore_sandbox', 'Bedrock AgentCore Sandbox'),
    'smol-sandbox.md': ('smol_sandbox', 'Smol Sandbox'),
    'boxlite-sandbox.md': ('boxlite_sandbox', 'BoxLite Sandbox'),
    'ssh-workspace.md': ('ssh_workspace', 'SSH Workspace'),
    'bubblewrap-sandbox.md': ('bubblewrap_sandbox', 'Bubblewrapped Workspace'),
    'repo-context.md': ('repo_context', 'Repo Context'),
    'report-stale-files.md': ('report_stale_files', 'Report Stale Files'),
    'repair-tool-arguments.md': ('repair_tool_arguments', 'Repair Tool Arguments'),
    'convert-files.md': ('convert_files', 'Convert Files'),
    'render-workflows.md': ('render', 'Render Workflows'),
    'researcher.md': ('researcher', 'Researcher'),
    'pydantic-ai-docs.md': ('pydantic_ai_docs', 'Pydantic AI Docs'),
    'exa-search.md': ('exa', 'Exa Search'),
    'playwright.md': ('playwright', 'Playwright Browser'),
    'computer-use.md': ('computer_use', 'Computer Use'),
    'youdotcom.md': ('youdotcom', 'You.com'),
    'keenable-search.md': ('keenable', 'Keenable Search'),
    'firecrawl-search.md': ('firecrawl', 'Firecrawl Search'),
    'macroscope.md': ('macroscope', 'Macroscope'),
    'browser-use.md': ('browser_use', 'Browser Use'),
    'cdp-browser.md': ('cdp_browser', 'CDP Browser'),
    'compaction.md': ('compaction', 'Compaction'),
    'tool-output-limits.md': ('tool_output_limits', 'Tool Output Limits'),
    'tool-bridge.md': ('tool_bridge', 'Tool Bridge'),
    'tool-call-judge.md': ('tool_call_judge', 'Tool Call Judge'),
    'approval-reviewer.md': ('approval_reviewer', 'Approval Reviewer'),
    'permissions.md': ('permissions', 'Permissions'),
    'warn-on-cache-busts.md': ('warn_on_cache_busts', 'Warn On Cache Busts'),
    'label-cross-model-history.md': ('label_cross_model_history', 'Label Cross Model History'),
    'step-persistence.md': ('step_persistence', 'Step Persistence'),
    'conversation-search.md': ('conversation_search', 'Conversation Search'),
    'work-log.md': ('work_log', 'Work Log'),
    'announce-current-time.md': ('announce_current_time', 'Announce Current Time'),
    'subagents.md': ('sub_agents', 'Subagents'),
    'peers.md': ('peers', 'Peers'),
    'timers.md': ('timers', 'Timers'),
    'dynamic-workflow.md': ('dynamic_workflow', 'Dynamic Workflow'),
    'planning.md': ('planning', 'Planning'),
    'plan-mode.md': ('plan_mode', 'Plan Mode'),
    'system-reminders.md': ('system_reminders', 'System Reminders'),
    'detect-loops.md': ('detect_loops', 'Detect Loops'),
    'tool-budgets.md': ('tool_budgets', 'Tool Budgets'),
    'report-remaining-budget.md': ('report_remaining_budget', 'Report Remaining Budget'),
    'report-tool-errors.md': ('report_tool_errors', 'Report Tool Errors'),
    'trajectory-judge.md': ('trajectory_judge', 'Trajectory Judge'),
    'refine-output.md': ('refine_output', 'Refine Output'),
    'require-verification.md': ('require_verification', 'Require Verification'),
    'wrap-up-at-limits.md': ('wrap_up_at_limits', 'Wrap Up At Limits'),
    'capability-creation.md': ('capability_creation', 'Runtime Capability Creation'),
    'dynamic-output.md': ('dynamic_output', 'Dynamic Output'),
    'guardrails.md': ('guardrails', 'Input, Output & Tool Guardrails'),
    'goal.md': ('goal', 'Goal'),
    'github.md': ('github', 'GitHub'),
    'google-workspace.md': ('google_workspace', 'Google Workspace'),
    'prompt-injection-defender.md': ('prompt_injection_defender', 'Prompt Injection Defender'),
    'artifact-scanning.md': ('artifact_scanning', 'Artifact Scanning'),
    'spend.md': ('spend_limits', 'Spend'),
    'localstack.md': ('localstack', 'LocalStack'),
    'logfire-mcp.md': ('logfire_mcp', 'Logfire MCP'),
    'linear.md': ('linear', 'Linear'),
    'notion.md': ('notion', 'Notion'),
    'ordinal.md': ('ordinal', 'Ordinal'),
    'grain.md': ('grain', 'Grain'),
    'day-ai.md': ('day_ai', 'Day AI'),
    'posthog.md': ('posthog', 'PostHog'),
    'pylon.md': ('pylon', 'Pylon'),
    'stackone.md': ('stackone', 'StackOne'),
    'slack.md': ('slack', 'Slack'),
    'acp.md': ('experimental/acp', 'ACP (Agent Client Protocol)'),
}


def _markdown_link_targets(text: str) -> list[str]:
    """Every `](target)` destination in the text -- so a bare path mention is not a link."""
    return re.findall(r'\]\(([^)\s]+)\)', text)


def _strip_frontmatter(text: str) -> str:
    if text.startswith('---\n'):
        end = text.find('\n---', 4)
        if end != -1:
            return text[end + 4 :]
    return text


def _heading_problem(h1: str) -> str | None:
    """Return why an H1 fails the name rule, or None if it is fine."""
    name = h1[2:].strip() if h1.startswith('# ') else h1.strip()
    if not name:
        return 'missing H1 heading'
    if name.lower() in _FORBIDDEN_HEADINGS:
        return f'"{name}" is a short/legacy form -- use the full capability name'
    for word in name.split():
        if word in _ALLOWED_CLASSNAME_HEADINGS:
            continue
        if re.search(r'[a-z][A-Z]', word):
            return f'"{name}" is ClassName-style ("{word}") -- use spaced words'
    return None


def _h1(text: str) -> str:
    for line in _strip_frontmatter(text).splitlines():
        if line.startswith('# '):
            return line
    return ''


def _lead_paragraph(text: str) -> str:
    """The first prose paragraph after the H1, skipping links, notes, and admonitions."""
    lines = _strip_frontmatter(text).splitlines()
    start = next((i + 1 for i, ln in enumerate(lines) if ln.startswith('# ')), 0)
    collected: list[str] = []
    in_fence = False
    for line in lines[start:]:
        stripped = line.strip()
        if in_fence:
            if stripped.startswith('```'):
                in_fence = False
            continue
        if not collected:
            if not stripped:
                continue
            if stripped.startswith('```'):
                in_fence = True
                continue
            # Skip non-prose preamble: headings, blockquotes, admonitions,
            # links/images, tables, and indented admonition bodies.
            if stripped.startswith(('#', '>', '!!!', '[', '![', '|')) or line.startswith('    '):
                continue
            collected.append(stripped)
        elif not stripped:
            break
        else:
            collected.append(stripped)
    return ' '.join(collected)


def test_strip_frontmatter_handles_missing_close() -> None:
    assert _strip_frontmatter('---\ntitle: x\n---\nbody') == '\nbody'
    # Opened but never closed -- returned unchanged rather than swallowing the file.
    assert _strip_frontmatter('---\nnot closed') == '---\nnot closed'
    assert _strip_frontmatter('no frontmatter') == 'no frontmatter'


def test_h1_missing_returns_empty() -> None:
    assert _h1('# Title\nbody') == '# Title'
    assert _h1('just prose, no heading') == ''


def test_heading_problem_flags_each_failure_mode() -> None:
    assert _heading_problem('') == 'missing H1 heading'
    assert _heading_problem('# Overflow') is not None  # forbidden short form
    assert _heading_problem('# SubAgents') is not None  # ClassName-style
    assert _heading_problem('# FileSystem') is None  # allowlisted ClassName
    assert _heading_problem('# Code Mode') is None


def test_lead_paragraph_skips_preamble_and_fences() -> None:
    doc = (
        '---\ntitle: x\n---\n'
        '# Title\n\n'
        '```python\ncode\n```\n\n'
        '> a note\n'
        '[Source](x)\n'
        '    indented body\n\n'
        'The real lead.\n\n'
        'second paragraph\n'
    )
    # Fenced block, blockquote, link, and indented lines are skipped; collection
    # stops at the blank line after the first prose paragraph.
    assert _lead_paragraph(doc) == 'The real lead.'
    # A lead that runs to EOF exercises multi-line collection and loop exhaustion.
    assert _lead_paragraph('# T\n\nline one\nline two') == 'line one line two'


def test_capability_doc_pages_discovered() -> None:
    # Guard against a moved docs root making every check below vacuously pass.
    assert len(_CAPABILITY_DOC_PAGES) >= 12
    # A new capability page must declare its module + expected heading here, so
    # the source-link and heading checks below stay page-specific.
    unmapped = sorted(p.name for p in _CAPABILITY_DOC_PAGES if p.name not in _CAPABILITY_PAGE_META)
    assert not unmapped, f'add {unmapped} to _CAPABILITY_PAGE_META (source module + expected heading)'


@pytest.mark.parametrize('page', _CAPABILITY_DOC_PAGES, ids=lambda p: p.name)
def test_doc_page_links_its_source(page: Path) -> None:
    module, _ = _CAPABILITY_PAGE_META[page.name]
    expected = f'{_SOURCE_LINK}{module}/'
    targets = _markdown_link_targets(page.read_text(encoding='utf-8'))
    assert any(expected in t for t in targets), (
        f'{page.relative_to(_ROOT)} must link its own source module as a Markdown link '
        f'(target containing `{expected}`), not just mention the prefix or link a different module.'
    )


@pytest.mark.parametrize('page', _CAPABILITY_DOC_PAGES, ids=lambda p: p.name)
def test_doc_page_heading_matches_capability(page: Path) -> None:
    _, expected_name = _CAPABILITY_PAGE_META[page.name]
    h1 = _h1(page.read_text(encoding='utf-8'))
    assert h1, f'{page.relative_to(_ROOT)} has no H1 heading.'
    actual = h1[2:].strip()
    assert actual == expected_name, (
        f'{page.relative_to(_ROOT)} H1 is "{actual}"; expected "{expected_name}" '
        '(doc filename, H1, and capability name must agree).'
    )


@pytest.mark.parametrize('page', _CAPABILITY_DOC_PAGES, ids=lambda p: p.name)
def test_doc_page_lead_is_purpose_first(page: Path) -> None:
    lead = _lead_paragraph(page.read_text(encoding='utf-8'))
    hit = next((h for h in _LEAD_HOOK_NAMES if h in lead), None)
    assert hit is None, (
        f'{page.relative_to(_ROOT)}: opening paragraph names the `{hit}` hook. '
        'Lead with the purpose (what it is for, when to use it); move mechanism lower.'
    )


@pytest.mark.parametrize(
    'page',
    [p for p in _CAPABILITY_DOC_PAGES if p.name != _ACP_PAGE],
    ids=lambda p: p.name,
)
def test_graduated_doc_page_has_no_experimental_framing(page: Path) -> None:
    text = page.read_text(encoding='utf-8')
    hit = next((m for m in _EXPERIMENTAL_MARKERS if m in text), None)
    assert hit is None, (
        f'{page.relative_to(_ROOT)}: graduated capability still carries experimental framing ({hit!r}). '
        'Only ACP keeps an experimental note; soften the rest to the README stability note.'
    )


_MERMAID_FENCE = re.compile(r'^```mermaid\n(.*?)^```', flags=re.DOTALL | re.MULTILINE)


@pytest.mark.parametrize('page', _CAPABILITY_DOC_PAGES, ids=lambda p: p.name)
def test_doc_page_diagrams_match_readme(page: Path) -> None:
    module, _ = _CAPABILITY_PAGE_META[page.name]
    readme = _PACKAGE / module / 'README.md'
    readme_diagrams = _MERMAID_FENCE.findall(readme.read_text(encoding='utf-8'))
    own = _MERMAID_FENCE.findall(page.read_text(encoding='utf-8'))
    # A README shared by several pages (`logfire`) carries every one of their diagrams. Each page
    # still carries its own and none of a sibling's, so one page can't hold the diagrams of both.
    siblings = [
        diagram
        for p in _CAPABILITY_DOC_PAGES
        if p != page and _CAPABILITY_PAGE_META[p.name][0] == module
        for diagram in _MERMAID_FENCE.findall(p.read_text(encoding='utf-8'))
    ]
    assert own or not readme_diagrams, f'{page.name} carries none of the Mermaid diagrams in its README.'
    assert not set(own) & set(siblings), f'{page.name} carries a Mermaid diagram of another page of `{module}`.'
    assert sorted(readme_diagrams) == sorted(own + siblings), (
        f'{page.name} and {readme.relative_to(_ROOT)} must carry the same Mermaid diagrams.'
    )


@pytest.mark.parametrize('package', _CAPABILITY_PACKAGES, ids=lambda p: str(p.relative_to(_ROOT)))
def test_capability_readme_heading_matches_capability(package: Path) -> None:
    problem = _heading_problem(_h1((package / 'README.md').read_text(encoding='utf-8')))
    assert problem is None, f'{package.relative_to(_ROOT) / "README.md"}: {problem}'


@pytest.mark.parametrize('package', _CAPABILITY_PACKAGES, ids=lambda p: str(p.relative_to(_ROOT)))
def test_capability_readme_links_source(package: Path) -> None:
    module = package.relative_to(_ROOT / 'pydantic_ai_harness').as_posix()
    expected = f'{_SOURCE_LINK}{module}/'
    targets = _markdown_link_targets((package / 'README.md').read_text(encoding='utf-8'))
    assert any(expected in t for t in targets), (
        f'{package.relative_to(_ROOT) / "README.md"} must link its own source module '
        f'(a Markdown link containing `{expected}`), so parity tooling can find the implementation.'
    )


# --- Telemetry sections ------------------------------------------------------
#
# Every capability README and its `docs/harness/` page has a `## Telemetry` section that lists what the capability
# adds to a trace (spans, span attributes, decisions, `execute_tool` attributes), the events and callbacks it offers,
# and any extra model or network calls, or says that it adds nothing and why (#9366).

_TELEMETRY_HEADING = re.compile(r'^## Telemetry[ \t]*$', re.MULTILINE)

# Capabilities whose README or docs page has no `## Telemetry` section yet. Each one's telemetry docs change in an open
# PR; remove the entry when that PR merges, which `test_telemetry_allowlist_entries_are_still_missing` enforces: it fails
# as soon as either document gains the section, so both surfaces are documented in the same change.
_TELEMETRY_PENDING = {
    'ask_user': '#13153',
    'background_tools': '#13152',
    'code_mode': '#13154',
    'compaction': '#13585',
    'approval_reviewer': '#13585',
    'dynamic_workflow': '#13154',
    'guardrails': '#14249',
    'playwright': '#13585',
    'spend_limits': '#14250',
    'sub_agents': '#13153',
    'tool_call_judge': '#13585',
    'tool_output_limits': '#13151',
    # #15569 (internal-agent instrumentation) rewrites these capabilities' telemetry docs.
    'advisor': '#15569',
    'model_router': '#15569',
    'system_reminders': '#15569',
    'trajectory_judge': '#15569',
}

_PAGE_OF_PACKAGE = {module: page for page, (module, _) in _CAPABILITY_PAGE_META.items()}


def _telemetry_documents(package: Path) -> dict[str, Path]:
    """The README and docs page of `package`, keyed by their path relative to the repository."""
    readme = package / 'README.md'
    documents = {str(readme.relative_to(_ROOT)): readme}
    page_name = _PAGE_OF_PACKAGE.get(package.relative_to(_PACKAGE).as_posix())
    # The durability engines that re-export core's integrations (`dbos`, `prefect`, `temporal`) have no docs page here.
    if page_name is not None:
        documents[f'docs/harness/{page_name}'] = _DOCS_DIR / page_name
    return documents


def _missing_telemetry(package: Path) -> list[str]:
    """The README and docs page of `package` that lack a `## Telemetry` heading."""
    return [
        name
        for name, path in _telemetry_documents(package).items()
        if not _TELEMETRY_HEADING.search(path.read_text(encoding='utf-8'))
    ]


@pytest.mark.parametrize('package', _CAPABILITY_PACKAGES, ids=lambda p: str(p.relative_to(_ROOT)))
def test_capability_documents_its_telemetry(package: Path) -> None:
    if package.name in _TELEMETRY_PENDING:
        pytest.skip(f'telemetry docs change in an open PR: {_TELEMETRY_PENDING[package.name]}')
    missing = _missing_telemetry(package)
    assert not missing, (
        f'{", ".join(missing)} must have a `## Telemetry` section listing the spans, span attributes, decisions, '
        '`execute_tool` attributes, events, callbacks and extra model or network calls the capability adds, or saying '
        'that it adds nothing and why. See "Telemetry" in src/pydantic_ai_harness/agent_docs/review-checklist.md.'
    )


@pytest.mark.parametrize('name', sorted(_TELEMETRY_PENDING))
def test_telemetry_allowlist_entries_are_still_missing(name: str) -> None:
    package = next((p for p in _CAPABILITY_PACKAGES if p.name == name), None)
    assert package is not None, f'`{name}` is not a capability package: remove it from `_TELEMETRY_PENDING`.'
    # Both documents stay pending together: one that gains the section while the other doesn't fails here, so the entry
    # can't keep skipping a surface that is still undocumented.
    documented = sorted(set(_telemetry_documents(package)) - set(_missing_telemetry(package)))
    assert not documented, (
        f'{", ".join(documented)} now documents its telemetry: add the `## Telemetry` section to the README and the '
        f'docs page alike, then remove `{name}` from `_TELEMETRY_PENDING` ({_TELEMETRY_PENDING[name]}).'
    )


@pytest.mark.parametrize('package', _CAPABILITY_PACKAGES, ids=lambda p: str(p.relative_to(_ROOT)))
def test_capability_readme_names_models_not_aliases(package: Path) -> None:
    """GitHub and PyPI render READMEs as-is, so the docs site's `{{ provider:size }}` model aliases stay literal there."""
    readme = (package / 'README.md').read_text(encoding='utf-8')
    assert not re.findall(r'\{\{\s*[\w-]+:[\w.-]+\s*\}\}', readme)


# The Coder blown-out example is repeated on four markdown surfaces (plus, parameterized,
# in src/pydantic_ai_harness/examples/coding_agent.py). They must stay byte-identical so no
# page drifts from what `coder_agent` actually is; see
# src/pydantic_ai_harness/agent_docs/docs-conventions.md.
_BLOWN_OUT_MARKER = '<!-- Keep this blown-out example in sync across'
_BLOWN_OUT_SURFACES = (
    '../../docs/harness/coder.md',
    '../../docs/harness/index.md',
    'README.md',
    'pydantic_ai_harness/coder/README.md',
)


def _blown_out_block(path: Path) -> str:
    # Docs pages name models by alias; the READMEs, which GitHub renders, name the models themselves.
    text = resolve_model_aliases(path.read_text(encoding='utf-8'))
    assert _BLOWN_OUT_MARKER in text, f'{path.relative_to(_ROOT)} lost its blown-out keep-in-sync marker'
    after = text.split(_BLOWN_OUT_MARKER, 1)[1]
    match = re.search(r'```python[^\n]*\n(.*?)```', after, flags=re.DOTALL)
    assert match, f'{path.relative_to(_ROOT)} has no python block after the blown-out marker'
    return match.group(1)


@pytest.mark.parametrize('surface', _BLOWN_OUT_SURFACES[1:])
def test_blown_out_example_is_identical_across_surfaces(surface: str) -> None:
    canonical = _blown_out_block(_ROOT / _BLOWN_OUT_SURFACES[0])
    assert _blown_out_block(_ROOT / surface) == canonical, (
        f'{surface} blown-out example differs from {_BLOWN_OUT_SURFACES[0]}; '
        'update all surfaces named in the keep-in-sync comment together.'
    )


def test_blown_out_example_matches_coder_defaults() -> None:
    block = _blown_out_block(_ROOT / _BLOWN_OUT_SURFACES[0])
    assert "capabilities=[LocalWorkspace('.'), Coder()]" in block
    example = (_ROOT / 'examples/coding_agent.py').read_text(encoding='utf-8')
    assert "name='coder'" in example and "capabilities=[LocalWorkspace(workspace or '.'), Coder()]" in example


@pytest.mark.parametrize('surface', ['README.md', '../../docs/harness/index.md'])
def test_coder_entry_page_describes_current_tools(surface: str) -> None:
    text = (_ROOT / surface).read_text(encoding='utf-8')
    introduction = text.split('## Capabilities', 1)[0]
    assert 'Shell commands are unrestricted' in introduction
    assert 'allowlisted shell' not in introduction
    assert 'explorer sub-agent' not in introduction
    assert 'no default instructions' not in introduction


# Removed MCP server classes: the per-transport `MCPServer*` classes and
# `FastMCPToolset` were replaced by `pydantic_ai.mcp.MCPToolset` (the MCP row in
# docs/migration.md). Harness docs pages and capability READMEs must reference the
# current API; the migration table's V1 column is the one place that keeps the
# old names, as the historical mapping. `MCPServerTool` and
# `TemporalMCPServer` contain `MCPServer` but are current symbols, so only the
# exact removed names are matched here.
_REMOVED_MCP_SYMBOLS = (
    'MCPServerStdio',
    'MCPServerSSE',
    'MCPServerStreamableHTTP',
    'MCPServerHTTP',
    'FastMCPToolset',
)
# docs/migration.md keeps the old names in the migration table's V1 column.
_REMOVED_MCP_SYMBOL_ALLOWLIST = frozenset({_ROOT / '../../docs/migration.md'})


def test_harness_docs_reference_no_removed_mcp_server_classes() -> None:
    repo_root = _ROOT.parent.parent
    scanned = sorted(_DOCS_DIR.glob('*.md'))
    scanned += [package / 'README.md' for package in _CAPABILITY_PACKAGES]
    scanned += sorted(_REMOVED_MCP_SYMBOL_ALLOWLIST)
    offenders: list[str] = []
    for path in scanned:
        if path in _REMOVED_MCP_SYMBOL_ALLOWLIST:
            continue
        text = path.read_text(encoding='utf-8')
        offenders += [
            f'{path.relative_to(repo_root)} references {symbol}' for symbol in _REMOVED_MCP_SYMBOLS if symbol in text
        ]
    assert not offenders, (
        'Removed MCP classes reappeared in harness docs; reference `pydantic_ai.mcp.MCPToolset` instead '
        '(docs/migration.md keeps the old names as the historical mapping):\n' + '\n'.join(offenders)
    )


_PROBLEM_TO_CAPABILITY_HEADING = '## From problem to capability'
# Both surfaces of the one capability index carry the problem-first table.
_PROBLEM_TO_CAPABILITY_SURFACES = ('../../docs/harness/index.md', 'README.md')
# (a phrase identifying one curated `## From problem to capability` row,
# the phrase in the packaged skill's Task Routing Table that routes the same need)
_PROBLEM_TO_SKILL_ROUTE = (
    ('retried or blocked', 'Add guardrails'),
    ('flooding the context window', 'limit large tool outputs'),
    ('specific directory', 'work in a specific directory'),
    ('spend ceiling', 'spend limits'),
    ('without making progress', 'loop detection'),
    ('malformed JSON', 'repair malformed tool arguments'),
    ('the whole run ends', 'report tool exceptions to the model'),
)


def _section(surface: str, heading: str) -> str:
    """The text of the section under `heading` on one surface, up to the next `##` heading."""
    text = (_ROOT / surface).read_text(encoding='utf-8')
    return text.split(f'\n{heading}\n', 1)[1].split('\n## ', 1)[0]


def _section_table_rows(surface: str, heading: str) -> list[str]:
    """The table rows, header included, of the section under `heading` on one surface."""
    return [line for line in _section(surface, heading).splitlines() if line.startswith('| ')]


def _without_link_targets(rows: list[str]) -> list[str]:
    return [re.sub(r'\]\([^)\s]+\)', ']', row) for row in rows]


def _problem_to_capability_rows(surface: str) -> list[str]:
    """The data rows of the curated problem-first table on one capability index surface."""
    lines = _section_table_rows(surface, _PROBLEM_TO_CAPABILITY_HEADING)
    return [line for line in lines if not line.startswith('| If your problem')]


@pytest.mark.parametrize('surface', _PROBLEM_TO_CAPABILITY_SURFACES)
def test_problem_to_capability_links_resolve(surface: str) -> None:
    """Every relative link in the problem-first table resolves on disk."""
    targets = _markdown_link_targets('\n'.join(_problem_to_capability_rows(surface)))
    assert targets, f'{surface} problem-to-capability table has no links'
    relative = [target.split('#', 1)[0] for target in targets if not target.startswith('https://')]
    unresolvable = [target for target in relative if not ((_ROOT / surface).parent / target).exists()]
    assert not unresolvable, f'{surface} problem-to-capability table links to missing paths: {unresolvable}'


def test_problem_to_capability_rows_match_across_surfaces() -> None:
    """The README and the docs index carry the same problem-first rows; only link targets differ."""
    docs, readme = (_without_link_targets(_problem_to_capability_rows(s)) for s in _PROBLEM_TO_CAPABILITY_SURFACES)
    assert readme == docs


_PACKAGES_HEADING = '## Pydantic AI, the harness SDK, `Coder`, and Pax'
_PACKAGES_SURFACES = ('../../docs/harness/index.md', 'README.md', '../pydantic_ai_pax/README.md')


@pytest.mark.parametrize('surface', _PACKAGES_SURFACES[1:])
def test_package_comparison_matches_across_surfaces(surface: str) -> None:
    """The Harness docs index and the Harness and Pax READMEs draw the same four-way distinction."""
    canonical = _without_link_targets(_section_table_rows(_PACKAGES_SURFACES[0], _PACKAGES_HEADING))
    assert [row.split(' | ', 1)[0] for row in canonical[1:]] == [
        '| [Pydantic AI] (`pydantic-ai`)',
        '| [Pydantic AI Harness] (`pydantic-ai-harness`)',
        '| [`Coder`]',
        '| [Pax] (`pydantic-ai-pax`)',
    ]
    assert _without_link_targets(_section_table_rows(surface, _PACKAGES_HEADING)) == canonical


_VERSION_POLICY_HEADING = '## Version policy'


def test_version_policy_matches_across_surfaces() -> None:
    """The README and the docs index state the same version policy, including what stays stable after 1.0."""
    docs, readme = (
        _without_link_targets(_section(surface, _VERSION_POLICY_HEADING).splitlines())
        for surface in ('../../docs/harness/index.md', 'README.md')
    )
    assert readme == docs
    assert '### After 1.0' in docs


def test_packaged_skill_routes_problem_index_needs() -> None:
    """Each curated problem in the docs index is routed by the packaged skill's Task Routing Table."""
    skill = (_PACKAGE / '.agents' / 'skills' / 'pydantic-ai-harness' / 'SKILL.md').read_text(encoding='utf-8')
    routing = skill.split('## Task Routing Table', 1)[1].split('\n## ', 1)[0]
    rows = '\n'.join(_problem_to_capability_rows(_PROBLEM_TO_CAPABILITY_SURFACES[0]))
    for index_phrase, route_phrase in _PROBLEM_TO_SKILL_ROUTE:
        assert index_phrase in rows, f'problem-to-capability table lost the row matching "{index_phrase}"'
        assert route_phrase in routing, f'packaged skill no longer routes "{route_phrase}"'
