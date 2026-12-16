"""Launcher values of the config-directory variables, before `.env` loads.

`pax acp` loads drop-in plugins from a directory derived from these variables, so a checkout `.env` must not
supply them. The snapshot travels from `__main__.main()` to `cli._launch` as an argument, so a `python -m`
launch shares it without module state.
"""

import os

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
