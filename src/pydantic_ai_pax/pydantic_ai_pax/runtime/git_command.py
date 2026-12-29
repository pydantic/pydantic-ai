"""Build argv and sanitized environments for Git commands Pax runs on its own."""

import os
from collections.abc import Mapping
from fnmatch import fnmatchcase

from pydantic_ai_harness.shell import LLM_API_KEY_ENV_PATTERNS
from pydantic_ai_pax.dotenv_loading import DOTENV_VARS_ENV, dotenv_var_names
from pydantic_ai_pax.models import hosted


class GitError(RuntimeError):
    """A `git` or `gh` command failed or timed out; the message is what it printed."""


def without_api_keys(environment: Mapping[str, str]) -> dict[str, str]:
    """`environment` minus LLM API keys and the variables a `.env` set: what commands Pax starts inherit.

    The agent's commands, and hooks and helpers Git runs, get no provider keys and no variable Pax loaded
    from a `.env`, as `environment`'s `PAX_DOTENV_VARS` names them, nor that variable itself; the `.env` is Pax's
    own configuration. Variables exported before Pax started pass through.
    """
    patterns = (*LLM_API_KEY_ENV_PATTERNS, *map(hosted.key_variable, hosted.ENDPOINTS))
    withheld = dotenv_var_names(environment) | {DOTENV_VARS_ENV}
    return {
        name: value
        for name, value in environment.items()
        if name not in withheld and not any(fnmatchcase(name, pattern) for pattern in patterns)
    }


def git_environment(*, batch_ssh: bool = False) -> dict[str, str]:
    """API-key-free environment for Pax's Git calls, disabling terminal prompts and optional locks."""
    env = {**without_api_keys(os.environ), 'GIT_TERMINAL_PROMPT': '0', 'GIT_OPTIONAL_LOCKS': '0'}
    if batch_ssh:
        # Never wait on a password or passphrase prompt nobody can see; the user's own SSH command is theirs.
        env.setdefault('GIT_SSH_COMMAND', 'ssh -o BatchMode=yes')
    return env


def git_options(*, hooks: bool = False) -> tuple[str, ...]:
    """Git `-c` options that disable `core.fsmonitor`, `log.showSignature`, and (unless `hooks=True`) `core.hooksPath`.

    Diff callers in `web/changes.py` and `runtime/git_actions.py` also pass `--no-textconv` alongside
    `--no-ext-diff` so `diff.<driver>.textconv` cannot run automatically; repositories using textconv drivers
    (such as `git-crypt` or `nbdime`) therefore show raw or binary diffs there instead of converted text.
    Clean and smudge `filter.<driver>.*` drivers are intentionally left enabled so Git LFS repositories keep
    working; this is hardening for Pax's automatic Git calls, not a guarantee that repository config cannot
    run programs.

    `safe.bareRepository=explicit` makes Git 2.38 or newer use a bare repository only when `--git-dir` or `GIT_DIR`
    names it; older Git ignores it.
    """
    options = (
        '-c',
        'core.fsmonitor=false',
        '-c',
        'log.showSignature=false',
        '-c',
        'safe.bareRepository=explicit',
    )
    if not hooks:
        return (*options, '-c', f'core.hooksPath={os.devnull}')
    return options


def git_command(git: str, *args: str, hooks: bool = False) -> list[str]:
    """Argv running `git`, the program `processes.git_executable` found, with `git_options(hooks=hooks)` and `args`."""
    return [git, *git_options(hooks=hooks), *args]
