"""Launcher values of the variables a launch-directory `.env` may not set for `pax acp`, taken before `.env` loads.

An editor launches `pax acp` in whatever checkout is open, so that checkout's `.env` must not move the plugin folder
(the config-directory variables), choose where telemetry, credentials and model requests go (endpoint, proxy and
certificate variables), or choose a program or code Pax runs (executable, Git and loader variables), even when the
checkout is trusted. `cli._load_launch_dotenv` takes the snapshot right before it loads a trusted folder's `.env`.

The module also records the names the launch folder's `.env` set in the `PAX_DOTENV_VARS` variable
(`load_dotenv_vars`, which `dotenv_loading.load_launch_dotenv` runs the load through), so the environment
`runtime.git_command.without_api_keys` builds for commands can leave them out.
"""

import os
from collections.abc import Callable, Mapping

from pydantic_ai_pax.dotenv_loading import TELEMETRY_PREFIXES

CONFIG_DIR_ENV_VARS = ('XDG_CONFIG_HOME', 'XDG_STATE_HOME', 'HOME', 'USERPROFILE', 'HOMEDRIVE', 'HOMEPATH')
"""Directory variables a checkout `.env` may not set for `pax acp`, whose plugin folder follows them."""

LAUNCHER_ONLY_ENV_VARS = (
    *CONFIG_DIR_ENV_VARS,
    'SSL_CERT_FILE',
    'SSL_CERT_DIR',
    'SSLKEYLOGFILE',
    'REQUESTS_CA_BUNDLE',
    'CURL_CA_BUNDLE',
    'AWS_CA_BUNDLE',
    'AWS_CONFIG_FILE',
    'AWS_SHARED_CREDENTIALS_FILE',
    'GOOGLE_APPLICATION_CREDENTIALS',
    'GOOGLE_EXTERNAL_ACCOUNT_ALLOW_EXECUTABLES',
    'DOCKER_HOST',
    'CONTAINER_HOST',
    'CHROME_PATH',
    'BROWSER',
    'EDITOR',
    'VISUAL',
    'PATH',
    'PATHEXT',
    'SHELL',
    'COMSPEC',
    'GIT_SSH',
    'GIT_SSH_COMMAND',
    'GIT_PROXY_COMMAND',
    'GIT_ASKPASS',
    'SSH_ASKPASS',
    'GIT_EXEC_PATH',
    'GIT_DIR',
    'GIT_WORK_TREE',
    'GIT_COMMON_DIR',
    'GIT_TEMPLATE_DIR',
    'LD_PRELOAD',
    'LD_AUDIT',
    'LD_LIBRARY_PATH',
    'BASH_ENV',
    'NODE_OPTIONS',
    'PYTHONPATH',
    'PYTHONSTARTUP',
    'PYTHONHOME',
)
"""Variables a checkout `.env` may not set for `pax acp`, matched case-insensitively."""

LAUNCHER_ONLY_ENV_PREFIXES = ('LOGFIRE_', *TELEMETRY_PREFIXES, 'AWS_ENDPOINT_URL', 'GIT_CONFIG', 'DYLD_')
"""Prefixes of telemetry, endpoint, Git configuration and loader variables a checkout `.env` may not set for `pax acp`."""

LAUNCHER_ONLY_ENV_SUFFIXES = ('_URL', '_API_BASE', '_ENDPOINT', '_PROXY')
"""Suffixes of endpoint and proxy variables a checkout `.env` may not set for `pax acp`."""


def is_launcher_only(name: str) -> bool:
    """Whether `pax acp` takes `name` only from its launcher, never from a `.env`."""
    upper = name.upper()
    return (
        upper in LAUNCHER_ONLY_ENV_VARS
        or upper.startswith(LAUNCHER_ONLY_ENV_PREFIXES)
        or upper.endswith(LAUNCHER_ONLY_ENV_SUFFIXES)
    )


def launcher_env_vars() -> dict[str, str | None]:
    """Snapshot the launcher-only variables as the launcher passed them, with `None` for unset config directories."""
    snapshot: dict[str, str | None] = {name: os.environ.get(name) for name in CONFIG_DIR_ENV_VARS}
    snapshot.update({name: value for name, value in os.environ.items() if is_launcher_only(name)})
    return snapshot


def restore_launcher_env(inherited: dict[str, str | None]) -> list[str]:
    """Drop launcher-only variables `.env` filled in for `pax acp`, restoring launcher values.

    Returns the names `.env` had set, sorted and escaped so a control byte in one cannot reach the terminal.
    """
    skipped = sorted(
        name for name, value in os.environ.items() if is_launcher_only(name) and inherited.get(name) != value
    )
    for name in skipped:
        os.environ.pop(name, None)
    for name, value in inherited.items():
        if value is not None:
            os.environ[name] = value
    return [ascii(name)[1:-1] for name in skipped]


DOTENV_VARS_ENV = 'PAX_DOTENV_VARS'
"""The variable naming, one per line, the variables Pax loaded from a `.env`, which commands it starts leave out.

Pax uses these values itself. A variable that was already exported is not named: the `.env` did not set it.
The names live in the environment they describe, so a process `/update` starts inherits them with the values,
and commands Pax starts build their environment from it far from startup.
"""


def dotenv_var_names(environment: Mapping[str, str]) -> set[str]:
    """The names `environment` records as loaded from a `.env`."""
    return set(environment.get(DOTENV_VARS_ENV, '').split('\n')) - {''}


def load_dotenv_vars(load: Callable[[], object]) -> None:
    """Run `load`, which applies a `.env` to `os.environ`, and add the names it set to `PAX_DOTENV_VARS`.

    An inherited `PAX_DOTENV_VARS` only adds names, so a preset value can never make Pax pass on more. One the
    `.env` itself sets is replaced: a checkout must not choose which launcher variables commands lose. For the same
    reason, a variable whose name holds a line break is removed again rather than named, as it would read back as
    other names.
    """
    inherited = dotenv_var_names(os.environ)
    before = set(os.environ)
    try:
        load()
    finally:
        added = set(os.environ) - before - {DOTENV_VARS_ENV}
        for name in [name for name in added if '\n' in name]:
            del os.environ[name]
            added.discard(name)
        names = inherited | added
        os.environ[DOTENV_VARS_ENV] = '\n'.join(sorted(names))
