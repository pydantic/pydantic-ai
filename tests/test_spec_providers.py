"""`pydantic_ai/agent/_spec_providers.py`, the provider table `AgentSpec` builds its JSON schema from.

The table is generated from the providers' signatures by `scripts/generate_spec_providers.py`, so it can only be
regenerated, and checked, where every provider's optional dependencies are installed at their locked versions: the
schemas of argument types from an SDK, and Pydantic's own output, can change between versions.
"""

from __future__ import annotations as _annotations

import subprocess
import sys
import tomllib
from importlib.metadata import PackageNotFoundError, packages_distributions, version
from pathlib import Path

import pytest

from pydantic_ai.agent._spec_providers import SPEC_PROVIDER_DEFS, SPEC_PROVIDERS
from pydantic_ai.agent.spec import _package_installed  # pyright: ignore[reportPrivateUsage]

sys.path.insert(0, str(Path(__file__).parents[1] / 'scripts'))

from generate_spec_providers import spec_providers

REGENERATE = 'Regenerate it with `uv run python scripts/generate_spec_providers.py`.'


def _unlocked_distributions() -> list[str]:
    """The distributions the table depends on whose installed version isn't the one in the committed `uv.lock`."""
    # Read from git, not the working tree: the lowest-versions job and the upgrade canary rewrite `uv.lock` before
    # they install, so the working-tree file would always match what they installed.
    try:
        lock = subprocess.run(
            ['git', 'show', 'HEAD:uv.lock'], cwd=Path(__file__).parent, capture_output=True, text=True, check=True
        ).stdout
    except (OSError, subprocess.CalledProcessError):  # pragma: no cover
        pytest.skip('reading the committed `uv.lock` needs `git` and a git checkout')
    locked = {(entry['name'], entry['version']) for entry in tomllib.loads(lock)['package'] if 'version' in entry}
    import_names = {package.split('.')[0] for provider in SPEC_PROVIDERS for package in provider.packages}
    distributions = {'pydantic', 'pydantic-core'} | {
        distribution for import_name in import_names for distribution in packages_distributions().get(import_name, [])
    }
    unlocked: list[str] = []
    for distribution in sorted(distributions):
        try:
            installed = version(distribution)
        except PackageNotFoundError:  # pragma: no cover
            continue
        if (distribution.lower().replace('_', '-'), installed) not in locked:  # pragma: lax no cover
            unlocked.append(f'{distribution} {installed}')
    return unlocked


@pytest.mark.xdist_group(name='torch')
@pytest.mark.slow(reason="regenerating the table imports every provider's SDK to read the providers' signatures")
def test_spec_providers_table_is_generated() -> None:
    """The checked-in provider table is what the generator builds from the providers' signatures."""
    # Unit (not VCR): this reads provider signatures.
    missing = sorted(
        {package for provider in SPEC_PROVIDERS for package in provider.packages if not _package_installed(package)}
    )
    if missing:  # pragma: lax no cover
        pytest.skip(f'generating the provider table needs every provider package, and {missing} are not installed')
    if unlocked := _unlocked_distributions():  # pragma: lax no cover
        pytest.skip(f'the provider table is generated with the `uv.lock` versions, and {unlocked} differ')

    providers, defs = spec_providers()

    assert [provider.class_key for provider in providers] == [provider.class_key for provider in SPEC_PROVIDERS], (
        f'The providers in `pydantic_ai/agent/_spec_providers.py` have drifted. {REGENERATE}'
    )
    for provider, checked_in in zip(providers, SPEC_PROVIDERS):
        assert provider == checked_in, f'Provider {provider.class_key!r} in the table has drifted. {REGENERATE}'
    assert defs == SPEC_PROVIDER_DEFS, f'The definitions in the provider table have drifted. {REGENERATE}'
