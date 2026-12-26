"""Pax offers an extra for every `pydantic-ai-slim` extra it does not deliberately skip.

`pydantic_ai_slim/pyproject.toml` is the source of truth: a new slim extra fails here until Pax mirrors it
or `EXCLUDED` names it with a reason. It reads the projects, not the installed metadata, so it is not a VCR test.
"""

import re
import tomllib
from pathlib import Path

import pytest

from tests.conftest import try_import

with try_import() as jinja_installed:
    import jinja2

ROOT = Path(__file__).parents[2]
THIS = 'tests/pax/test_provider_extras.py'

EXCLUDED: dict[str, str] = {
    'logfire': 'Pax depends on `logfire[httpx]` directly.',
    'sentence-transformers': 'Embeddings only; Pax runs no embedder.',
    'voyageai': 'Embeddings only; Pax runs no embedder.',
    'duckduckgo': 'A tool, not a model provider; plugins install tools through `pydantic-ai-harness` extras.',
    'tavily': 'A tool, not a model provider; plugins install tools through `pydantic-ai-harness` extras.',
    'exa': 'A tool, not a model provider; plugins install tools through `pydantic-ai-harness` extras.',
    'web-fetch': 'A tool, not a model provider; plugins install tools through `pydantic-ai-harness` extras.',
    'cli': 'The `clai` CLI; Pax is its own CLI and depends on what it needs directly.',
    'realtime': 'Speech-to-speech sessions, which Pax does not run.',
    'openai-realtime': 'Speech-to-speech sessions, which Pax does not run.',
    'google-realtime': 'Speech-to-speech sessions, which Pax does not run.',
    'xai-realtime': 'Speech-to-speech sessions, which Pax does not run.',
    'elevenlabs-agents-realtime': 'Speech-to-speech sessions, which Pax does not run.',
    'elevenlabs-realtime': 'Speech-to-speech sessions, which Pax does not run.',
    'fishaudio-agents-realtime': 'Speech-to-speech sessions, which Pax does not run.',
    'mcp': 'Installed by default.',
    'mcp-tasks': 'Explicit MCP task execution pulls the FastMCP server stack; Pax does not use it.',
    'mcp-skills': 'Skills that MCP servers publish, which Pax does not turn on with `include_skills`.',
    'evals': 'Pydantic Evals, which Pax does not use.',
    'ui': 'UI adapters mounted in your own app; Pax serves its own web UI.',
    'ag-ui': 'UI adapters mounted in your own app; Pax serves its own web UI.',
    'web': '`Agent.to_web()`; Pax serves its own web UI with dependencies it declares.',
    'retries': 'The legacy HTTPX retry helpers, which Pax does not use.',
    'temporal': 'Durable execution, which Pax does not use.',
    'dbos': 'Durable execution, which Pax does not use.',
    'prefect': 'Durable execution, which Pax does not use.',
    'hatchet': 'Durable execution, which Pax does not use.',
    'spec': 'YAML agent specs, which Pax does not load.',
    'jsonschema': '`StructuredDict(validate=True)`, which Pax does not use.',
    'claude-agent': '170 MB, so `/login claude-agent` installs it on demand; for your own use only, as its docs page says.',
}
"""The `pydantic-ai-slim` extras Pax does not mirror, each with the reason."""

LOCAL = 'local'
"""The `/workspace` extra `all` leaves out: its SDKs have no Windows wheel."""


def _extras(path: Path) -> dict[str, list[str]]:
    return tomllib.loads(path.read_text(encoding='utf-8'))['tool']['hatch']['metadata']['hooks'][
        'uv-dynamic-versioning'
    ]['optional-dependencies']


def _pin(dependencies: list[str], package: str) -> str:
    """The version pin Pax's dependency on `package` uses, such as `==1.{{ minor }}...`."""
    [requirement] = [dependency for dependency in dependencies if dependency.startswith(package)]
    # The bracketless spelling has no `]` of its own to split on; the pin follows the package name.
    return requirement.partition(']')[2] if requirement.startswith(f'{package}[') else requirement[len(package) :]


SLIM = _extras(ROOT / 'pydantic_ai_slim' / 'pyproject.toml')
PAX_PROJECT = tomllib.loads((ROOT / 'src' / 'pydantic_ai_pax' / 'pyproject.toml').read_text())
PAX_HOOK = PAX_PROJECT['tool']['hatch']['metadata']['hooks']['uv-dynamic-versioning']
PAX: dict[str, list[str]] = PAX_HOOK['optional-dependencies']
SLIM_PIN = _pin(PAX_HOOK['dependencies'], 'pydantic-ai-slim')
HARNESS_PIN = _pin(PAX_HOOK['dependencies'], 'pydantic-ai-harness')
MIRRORED = [name for name in SLIM if name not in EXCLUDED]


def test_excluded_extras_exist_in_slim() -> None:
    gone = sorted(set(EXCLUDED) - set(SLIM))
    assert not gone, f'`pydantic-ai-slim` no longer has {gone}: remove them from `EXCLUDED` in {THIS}.'


def test_pax_mirrors_every_slim_extra_it_does_not_exclude() -> None:
    mirrored = {name: deps for name, deps in PAX.items() if name != 'all' and deps[0].startswith('pydantic-ai-slim[')}
    expected = {name: [f'pydantic-ai-slim[{name}]{SLIM_PIN}'] for name in MIRRORED}
    assert mirrored == expected, (
        "Pax's provider extras in src/pydantic_ai_pax/pyproject.toml must be every `pydantic-ai-slim` extra "
        f"except those in `EXCLUDED` in {THIS}, each pinned like Pax's own `pydantic-ai-slim` dependency. "
        'For a new slim extra, add it to Pax (and `all`) or exclude it with a reason.'
    )


def test_all_installs_every_extra_but_local_or_agent37() -> None:
    # `agent37` is excluded here on purpose, not by the bracket filter alone: its dependency carries no
    # bracketed extra, because the base harness package already ships its backend, so `all` names no
    # `agent37` for it to install and every Pax install already has it.
    assert PAX['agent37'][0].startswith('pydantic-ai-harness==')
    sandboxes = sorted(
        name for name, deps in PAX.items() if name != LOCAL and deps[0].startswith('pydantic-ai-harness[')
    )
    assert PAX['all'] == [
        f'pydantic-ai-slim[{",".join(sorted(MIRRORED))}]{SLIM_PIN}',
        f'pydantic-ai-harness[{",".join(sandboxes)}]{HARNESS_PIN}',
    ], (
        "Pax's `all` extra in src/pydantic_ai_pax/pyproject.toml must list every other extra but `local` and `agent37` (whose backend the base harness package ships)."
    )


def test_pax_versions_and_pins_the_harness_like_the_harness_versions_itself() -> None:
    """Pax 1.N.P pins Harness 1.N.P, so both apply the same minor offset to the Pydantic AI tag."""
    harness_format = tomllib.loads((ROOT / 'src' / 'pydantic_ai_harness' / 'pyproject.toml').read_text())['tool'][
        'uv-dynamic-versioning'
    ]['format-jinja']
    assert PAX_PROJECT['tool']['uv-dynamic-versioning']['format-jinja'] == harness_format
    requirements = [*PAX_HOOK['dependencies'], *(dep for deps in PAX.values() for dep in deps)]
    # Both spellings: `pydantic-ai-harness[...]`, and the bracketless pin `agent37` uses.
    pins = {_pin([dep], 'pydantic-ai-harness') for dep in requirements if dep.startswith('pydantic-ai-harness')}
    assert pins == {f'=={harness_format}'}


@pytest.mark.skipif(not jinja_installed(), reason='jinja2 not installed')
def test_harness_and_pax_versions_render_from_the_pydantic_ai_tag() -> None:  # pragma: lax no cover
    """Pydantic AI 2.(K+N).P renders 1.N.P, and a checkout without tags (minor 0) still renders a valid 1.0.x."""
    for package in ('pydantic_ai_harness', 'pydantic_ai_pax'):
        template = tomllib.loads((ROOT / 'src' / package / 'pyproject.toml').read_text())['tool'][
            'uv-dynamic-versioning'
        ]['format-jinja']
        [offset] = re.findall(r'\[minor - (\d+), 0\] \| max', template)
        k = int(offset)

        def render(minor: int, patch: int = 0, distance: int = 0, template: str = template) -> str:
            return jinja2.Template(template).render(minor=minor, patch=patch, distance=distance, commit='abc1234')

        assert render(k) == '1.0.0', package
        assert render(k + 4) == '1.4.0', package
        assert render(k + 4, patch=2, distance=3) == '1.4.2.dev3+abc1234', package
        assert render(0) == '1.0.0', package
        assert render(0, distance=5) == '1.0.0.dev5+abc1234', package


def test_every_pax_extra_is_a_provider_a_sandbox_or_all() -> None:
    """So the two tests above see every extra: a new kind of extra needs a decision about `all`."""
    # A dependency with no bracketed extra (`pydantic-ai-harness==...` for `agent37`) is still the harness kind.
    kinds = {name: re.split(r'\[|==', deps[0])[0] for name, deps in PAX.items() if name != 'all' and len(deps) == 1}
    assert set(kinds) | {'all'} == set(PAX)
    assert set(kinds.values()) == {'pydantic-ai-slim', 'pydantic-ai-harness'}
