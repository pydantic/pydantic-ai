"""Claude Agent provider: the user's logged-in Claude account, through their own unmodified Claude Code.

The provider never reads, stores or forwards Claude credentials. It starts Claude Code through the Claude Agent SDK,
and Claude Code signs its requests with whatever login the user set up for it (`claude auth login`), the way it does
when the user runs it themselves.
"""

from __future__ import annotations as _annotations

from pathlib import Path
from types import TracebackType
from typing import Self

from pydantic_ai._genai_prices import lookup_context_window
from pydantic_ai.profiles import ModelProfile, merge_profile
from pydantic_ai.profiles.claude_agent import claude_agent_model_profile

from .anthropic import AnthropicProvider

try:
    import httpx2
    from anthropic import AsyncAnthropic

    from ._claude_agent_sessions import ClaudeCodeOptions, ClaudeCodeSessions, ClaudeCodeTransport
except ImportError as _import_error:  # pragma: lax no cover
    raise ImportError(
        'Please install the `anthropic` and `claude-agent-sdk` packages to use the Claude Agent provider, '
        'you can use the `claude-agent` optional group — `pip install "pydantic-ai-slim[claude-agent]"`'
    ) from _import_error

__all__ = ('ClaudeAgentProvider',)


class ClaudeAgentProvider(AnthropicProvider):
    """Provider for the user's logged-in Claude account, on any Claude subscription that includes Claude Code.

    Requests go to a process of Anthropic's official Claude Code, started through the
    [Claude Agent SDK](https://code.claude.com/docs/en/agent-sdk/overview), not over the network from this process.
    Claude Code signs them with the user's own login; Pydantic AI never handles the credentials. Each conversation keeps
    its process while the provider, the model or an agent run using it is entered, so Claude Code's prompt cache carries
    over from one request to the next.
    """

    def __init__(self, *, cli_path: str | Path | None = None, cwd: str | Path | None = None) -> None:
        """Create a new Claude Agent provider.

        Args:
            cli_path: The `claude` executable to run. Defaults to the one bundled with the `claude-agent-sdk`
                package, or, when the installed package bundles none, the first `claude` on `PATH` or in Claude
                Code's usual install locations. Use Claude Code 2.1.248 or later. Older versions may ignore the
                setting that keeps the text they're sent verbatim, so an `@path` mention in a prompt or tool result
                may put that local file's contents in the request, and a leading `/command` may run a slash
                command. Claude Code only logs a warning.
            cwd: The working directory Claude Code runs in, which it tells the model about. Defaults to the current
                working directory. Claude Code's own tools are off, so the agent's tools run in Pydantic AI's process,
                and capabilities that work with files use the directory they're given, not this one.
        """
        self._sessions = ClaudeCodeSessions(ClaudeCodeOptions(cli_path=cli_path, cwd=cwd))
        transport = ClaudeCodeTransport(self._sessions)
        client = AsyncAnthropic(
            api_key='claude-agent',
            base_url='https://claude-agent.invalid',
            http_client=httpx2.AsyncClient(transport=transport, trust_env=False),
            # `anthropic>=2` defaults to an API version that rejects sampling settings, which `AnthropicModel`
            # warns about. That doesn't apply here: requests only reach the in-process Claude Code transport.
            default_headers={'anthropic-version': '2023-06-01'},
        )
        super().__init__(anthropic_client=client)

    @property
    def name(self) -> str:
        return 'claude-agent'

    @property
    def canonical_system(self) -> str:
        # Claude Code's search results have no encrypted content. The Anthropic API rejects them on replay.
        return 'claude-agent'

    @property
    def compatible_systems(self) -> frozenset[str]:
        # Claude Code can replay Anthropic history, including older Claude Agent responses stamped `anthropic`.
        # `replay_blocks` turns searches into text and removes citations.
        return frozenset({'anthropic'})

    @staticmethod
    def model_profile(model_name: str) -> ModelProfile | None:
        # Claude Code serves the Claude API's models, so their deprecation dates and context windows still apply. The
        # context window is looked up as Anthropic's, since this provider's name and URL are its own.
        profile = merge_profile(AnthropicProvider.model_profile(model_name), claude_agent_model_profile(model_name))
        context_window = lookup_context_window(model_name, provider_name='anthropic')
        return (
            profile if context_window is None else merge_profile(profile, ModelProfile(context_window=context_window))
        )

    async def __aenter__(self) -> Self:
        await super().__aenter__()
        self._sessions.acquire()
        return self

    async def __aexit__(
        self,
        exc_type: type[BaseException] | None,
        exc_val: BaseException | None,
        exc_tb: TracebackType | None,
    ) -> bool | None:
        try:
            await self._sessions.release_lease()
        finally:
            suppress = await super().__aexit__(exc_type, exc_val, exc_tb)
        return suppress
