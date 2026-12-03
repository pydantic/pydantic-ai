"""Build argv for Git commands Pax runs on its own, without config-driven side effects."""

import os


def git_command(*args: str, hooks: bool = False) -> list[str]:
    """`git` argv for `args` with config-driven helpers disabled (`core.fsmonitor`, `log.showSignature`).

    Hooks are also disabled via `core.hooksPath` unless `hooks=True` (for user-initiated commands such as
    `git commit`, `git push`, or `git worktree add`).
    """
    command = [
        'git',
        '-c',
        'core.fsmonitor=false',
        '-c',
        'log.showSignature=false',
    ]
    if not hooks:
        command.extend(['-c', f'core.hooksPath={os.devnull}'])
    command.extend(args)
    return command
