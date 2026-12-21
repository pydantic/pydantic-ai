"""Pax's model integrations. Submodules load on demand; this package stays cheap to import."""

from collections.abc import Iterable

PAX_PROVIDERS = frozenset(
    {
        'anthropic-compatible',
        'chain',
        'claude-agent',
        'deepinfra',
        'github-copilot',
        'openai-codex',
        'openai-compatible',
        'openrouter',
        'orcarouter',
        'refuseless',
        'synthetic',
        'vllm',
    }
)
"""Prefixes Pax's own model resolver handles before Pydantic AI sees the name."""

COMPATIBLE = ('openai-compatible', 'anthropic-compatible')
"""Connections to any server with that API: a base URL, an optional key, and the models its `/v1/models` lists."""

DEPRECATED_CONNECTIONS = {'vllm': 'openai-compatible'}
"""Earlier connection names that still run their saved connections, as the connection they became."""

CONNECTIONS = ('openrouter', *COMPATIBLE, *DEPRECATED_CONNECTIONS)
"""Providers whose account is a saved connection; the default one is what `/model add` connects."""

LOGINS = ('openai-codex', 'github-copilot', 'claude-agent')
"""`/login NAME` sign-ins Pax ships, named after the model prefix each one unlocks."""

COPILOT_ENV_TOKENS = ('GITHUB_COPILOT_API_KEY', 'GITHUB_COPILOT_API_TOKEN', 'COPILOT_GITHUB_TOKEN')
"""Environment variables accepted for GitHub Copilot's default profile when no login is saved."""

LOGIN_ALIASES = {'codex': 'openai-codex', 'copilot': 'github-copilot', 'claude-code': 'claude-agent'}
"""Earlier sign-in names `/login` still accepts."""


class SignInCancelled(str):
    """The message of a sign-in the user cancelled, so `/login` callers need not read it to tell."""

    __slots__ = ()


def login_names(plugin_logins: Iterable[str] = ()) -> tuple[str, ...]:
    """What `/login` lists and completes: Pax's sign-ins, then the ones plugins add."""
    return (*LOGINS, *sorted(set(plugin_logins)))
