"""Keep the front pages in sync: docs/index.md and README.md tell one story on two surfaces.

See the "Front pages" section of docs/AGENTS.md for the full contract.
"""

from __future__ import annotations as _annotations

import re
from pathlib import Path

from .docs_model_aliases import resolve_model_aliases

ROOT = Path(__file__).parent.parent

# Each marker identifies one example that must stay code-identical between the
# docs index and the README (comments and annotation markers excluded).
MIRRORED_EXAMPLE_MARKERS = [
    'Advisor(',
    'ClearToolResults(), ToolOutputLimits(), RepairToolArguments()',
    'class Sentiment(BaseModel):',
    'class ResearchWorkflow(PydanticAIWorkflow):',
    'ImageGenerator(',
    'agent.realtime(',
    'class SupportDependencies:',
]

FRONT_PAGES = [ROOT / 'docs' / 'index.md', ROOT / 'README.md', ROOT / 'docs' / 'interfaces.md']


def _python_blocks(text: str) -> list[str]:
    """Extract python fence bodies, dedenting tab-indented docs blocks."""
    blocks: list[str] = []
    for m in re.finditer(r'^( *)```python[^`\n]*\n(.*?)\n\1```', text, re.S | re.M):
        indent, body = m.group(1), m.group(2)
        if indent:
            body = '\n'.join(line[len(indent) :] if line.strip() else '' for line in body.splitlines())
        blocks.append(body)
    return blocks


def _normalize(block: str) -> str:
    """Strip comments and annotation markers so annotated and plain-comment variants compare on code alone."""
    lines: list[str] = []
    for line in block.splitlines():
        line = re.sub(r'\s*#.*$', '', line).rstrip()
        lines.append(line)
    return '\n'.join(line for line in lines if line).strip()


def test_mirrored_examples_are_code_identical():
    # The docs index names models by alias; the README, which GitHub renders, names the models themselves.
    index_text = resolve_model_aliases((ROOT / 'docs' / 'index.md').read_text())
    index_blocks = [_normalize(b) for b in _python_blocks(index_text)]
    readme_blocks = [_normalize(b) for b in _python_blocks((ROOT / 'README.md').read_text())]
    for marker in MIRRORED_EXAMPLE_MARKERS:
        index_matches = [b for b in index_blocks if marker in b]
        readme_matches = [b for b in readme_blocks if marker in b]
        assert index_matches, f'mirrored example missing from docs/index.md: {marker!r}'
        assert readme_matches, f'mirrored example missing from README.md: {marker!r}'
        assert index_matches[0] == readme_matches[0], (
            f'front-page example diverged between docs/index.md and README.md: {marker!r}'
        )


WORKSPACE_SPELLINGS = ('Workspace(', 'Sandbox(', 'Container(')
"""What a workspace is called, loosely enough to accept every one we document.

Each entry in `docs/workspace.md#supported-workspaces` ends in one of these three: `LocalWorkspace`,
`WindowsWorkspace`, `SSHWorkspace` and `BubblewrappedWorkspace`; `SmolSandbox`, `ModalSandbox`,
`E2BSandbox` and the other sandboxes; `DockerContainer`. Matching only `Workspace(` would fail an
example that took the front page's own advice and swapped in `DockerContainer()`.
"""


def test_front_page_coder_examples_name_a_workspace():
    """A `Coder` example without a workspace is broken: the run fails at its start.

    Nothing else catches it. `find_filter_examples` in `tests/test_examples.py` drops every README
    fence whose source mentions `pydantic_ai_harness`, so these snippets are never executed there,
    and their `docs/index.md` twins carry `test="skip"`. The parity test above compares the two
    surfaces against each other, and they agreed while both were wrong.
    """
    for path in FRONT_PAGES:
        for block in _python_blocks(path.read_text(encoding='utf-8')):
            if 'Coder(' not in block and 'FileSystem(' not in block:
                continue
            # Comments stripped first: the front page's own comment names `DockerContainer()` as an
            # alternative, so matching the raw block would pass on that comment with no workspace left.
            code = re.sub(r'#.*$', '', block, flags=re.MULTILINE)
            assert any(spelling in code for spelling in WORKSPACE_SPELLINGS), (
                f'{path.relative_to(ROOT)} has a capabilities example with `Coder()` or its blocks but no '
                "workspace. A run without one fails at its start, so add one: `LocalWorkspace('.')` from "
                '`pydantic_ai.capabilities`, or any of the sandboxes in '
                'docs/workspace.md#supported-workspaces.'
            )


def test_front_pages_have_no_em_dashes():
    for path in FRONT_PAGES:
        assert '—' not in path.read_text(), f'em dash found in {path.relative_to(ROOT)}'
