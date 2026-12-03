"""Build argv for Git commands Pax runs on its own, disabling selected config-driven helpers."""

import os


def git_options(*, hooks: bool = False) -> tuple[str, ...]:
    """Git `-c` options that disable `core.fsmonitor`, `log.showSignature`, and (unless `hooks=True`) `core.hooksPath`.

    Clean and smudge `filter.<driver>.*` drivers are intentionally left enabled so Git LFS repositories keep
    working; this is hardening for Pax's automatic Git calls, not a guarantee that repository config cannot
    run programs.
    """
    options = ('-c', 'core.fsmonitor=false', '-c', 'log.showSignature=false')
    if not hooks:
        return (*options, '-c', f'core.hooksPath={os.devnull}')
    return options


def git_command(*args: str, hooks: bool = False) -> list[str]:
    """`git` argv for `args` prefixed with `git_options(hooks=hooks)`."""
    return ['git', *git_options(hooks=hooks), *args]
