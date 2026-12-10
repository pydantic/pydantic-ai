"""Launcher values of the config-directory variables, before `.env` loads.

`pax acp` loads drop-in plugins from a directory derived from these variables, so a checkout `.env` must not supply them. Kept out of `__main__` so `python -m pydantic_ai_pax acp` shares the snapshot instead of re-initializing it.
"""

import os

CONFIG_DIR_ENV_VARS = ('XDG_CONFIG_HOME', 'XDG_STATE_HOME', 'HOME', 'USERPROFILE')
"""Directory variables a checkout `.env` may not set for `pax acp`, whose plugin folder follows them."""

LAUNCHER_ENV_VARS: dict[str, str | None] | None = None
"""Launcher values of `CONFIG_DIR_ENV_VARS`, taken before `.env` loads; restored for `pax acp` in `cli._launch`."""


def take_launcher_env_vars() -> dict[str, str | None]:
    """Snapshot the config-directory variables as the launcher passed them."""
    global LAUNCHER_ENV_VARS
    LAUNCHER_ENV_VARS = {name: os.environ.get(name) for name in CONFIG_DIR_ENV_VARS}
    return LAUNCHER_ENV_VARS


def restore_config_dir_env(inherited: dict[str, str | None]) -> None:
    """Drop config-directory variables `.env` filled in for `pax acp`, restoring launcher values."""
    for name, value in inherited.items():
        if value is None:
            os.environ.pop(name, None)
        else:
            os.environ[name] = value
