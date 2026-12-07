"""Build argv for Git commands Pax runs on its own, disabling selected config-driven helpers."""

import os


def git_options(*, hooks: bool = False) -> tuple[str, ...]:
    """Git `-c` options that disable `core.fsmonitor`, `log.showSignature`, and (unless `hooks=True`) `core.hooksPath`.

    Diff callers in `web/changes.py` and `runtime/git_actions.py` also pass `--no-textconv` alongside
    `--no-ext-diff` so `diff.<driver>.textconv` cannot run automatically; repositories using textconv drivers
    (such as `git-crypt` or `nbdime`) therefore show raw or binary diffs there instead of converted text.
    Clean and smudge `filter.<driver>.*` drivers are intentionally left enabled so Git LFS repositories keep
    working; this is hardening for Pax's automatic Git calls, not a guarantee that repository config cannot
    run programs.
    """
    options = ('-c', 'core.fsmonitor=false', '-c', 'log.showSignature=false')
    if not hooks:
        return (*options, '-c', f'core.hooksPath={os.devnull}')
    return options


def git_command(git: str, *args: str, hooks: bool = False) -> list[str]:
    """Argv running `git`, the program `processes.git_executable` found, with `git_options(hooks=hooks)` and `args`."""
    return [git, *git_options(hooks=hooks), *args]
