"""Launcher values of the variables a launch-directory `.env` may not set for `pax acp`, taken before `.env` loads.

An editor launches `pax acp` in whatever checkout is open, so that checkout's `.env` must not move the plugin folder
(the config-directory variables) or Codex's global instructions (`CODEX_HOME`), choose where telemetry, credentials
and model requests go (endpoint, proxy and certificate variables), or choose a program or code Pax runs (executable,
Git and loader variables), even when the checkout is trusted. `cli._load_launch_dotenv` takes the snapshot right before
it loads a trusted folder's `.env`.
"""

import os

from pydantic_ai_pax.dotenv_loading import IGNORED_LOGFIRE_BASE_URL_ENV, TELEMETRY_PREFIXES

CONFIG_DIR_ENV_VARS = ('XDG_CONFIG_HOME', 'XDG_STATE_HOME', 'HOME', 'USERPROFILE', 'HOMEDRIVE', 'HOMEPATH')
"""Directory variables a checkout `.env` may not set for `pax acp`, whose plugin folder follows them."""

LAUNCHER_ONLY_ENV_VARS = (
    *CONFIG_DIR_ENV_VARS,
    'CODEX_HOME',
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
    if name.upper() == IGNORED_LOGFIRE_BASE_URL_ENV:
        return False  # Pax's own record that a `.env` set LOGFIRE_BASE_URL; never a user-facing notice name.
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
