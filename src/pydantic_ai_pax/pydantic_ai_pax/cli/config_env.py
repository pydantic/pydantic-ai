"""Launcher values of the config-directory variables, before `.env` loads.

`pax acp` loads drop-in plugins from a directory derived from these variables, so a checkout `.env` must not
supply them. The snapshot travels from `__main__.main()` to `cli._launch` as an argument, so a `python -m`
launch shares it without module state.
"""

import os
from collections.abc import Callable

CONFIG_DIR_ENV_VARS = ('XDG_CONFIG_HOME', 'XDG_STATE_HOME', 'HOME', 'USERPROFILE', 'HOMEDRIVE', 'HOMEPATH')
"""Directory variables a checkout `.env` may not set for `pax acp`, whose plugin folder follows them."""


def launcher_env_vars() -> dict[str, str | None]:
    """Snapshot the config-directory variables as the launcher passed them."""
    return {name: os.environ.get(name) for name in CONFIG_DIR_ENV_VARS}


def restore_config_dir_env(inherited: dict[str, str | None]) -> None:
    """Drop config-directory variables `.env` filled in for `pax acp`, restoring launcher values."""
    for name, value in inherited.items():
        if value is None:
            os.environ.pop(name, None)
        else:
            os.environ[name] = value


DOTENV_VARS: set[str] = set()
"""Names a `.env` set in this process at startup, kept out of the environment of commands Pax starts.

Pax uses these values itself. A variable that was already exported is not in here: the `.env` did not set it.
This registry is process state because the `.env` is applied to the process environment, and commands
Pax starts build their environment from it far from startup.
"""


def load_dotenv_vars(load: Callable[[], object]) -> None:
    """Run `load`, which applies a `.env` to `os.environ`, and record the names it set."""
    before = set(os.environ)
    try:
        load()
    finally:
        DOTENV_VARS.update(set(os.environ) - before)
