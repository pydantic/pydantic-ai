"""Pax's model integrations. Submodules load on demand; this package stays cheap to import."""

from collections.abc import Iterable

CLAI_PROVIDERS = frozenset(
    {
        'chain',
        'deepinfra',
        'github-copilot',
        'openai-codex',
        'openrouter',
        'orcarouter',
        'refuseless',
        'synthetic',
        'vllm',
    }
)
"""Prefixes Pax's own model resolver handles before Pydantic AI sees the name."""

LOGINS = ('openai-codex', 'github-copilot')
"""`/login NAME` sign-ins Pax ships, named after the model prefix each one unlocks."""

LOGIN_ALIASES = {'codex': 'openai-codex', 'copilot': 'github-copilot'}
"""Earlier sign-in names `/login` still accepts."""


class SignInCancelled(str):
    """The message of a sign-in the user cancelled, so `/login` callers need not read it to tell."""

    __slots__ = ()


def login_names(plugin_logins: Iterable[str] = ()) -> tuple[str, ...]:
    """What `/login` lists and completes: Pax's sign-ins, then the ones plugins add."""
    return (*LOGINS, *sorted(set(plugin_logins)))
