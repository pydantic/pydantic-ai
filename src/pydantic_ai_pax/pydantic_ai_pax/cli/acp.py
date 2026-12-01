"""`pax acp`: the stock agent served to an Agent Client Protocol client, such as an editor, on stdin and stdout.

stdout carries the protocol alone, so anything else Pax says goes to stderr.
"""

import sys
from collections.abc import AsyncGenerator, Mapping
from contextlib import asynccontextmanager
from pathlib import Path

import acp
from acp import schema
from anyio import to_thread

from pydantic_ai.capabilities import AgentCapability
from pydantic_ai.messages import ToolCallPart
from pydantic_ai.models import Model
from pydantic_ai.usage import UsageLimits
from pydantic_ai_harness.experimental.acp import (
    ACPSession,
    ACPSessionConfig,
    PydanticAIACPAgent,
    ToolCallPresentation,
    chain_presenters,
    default_coding_presenter,
)
from pydantic_ai_harness.permissions import Permissions
from pydantic_ai_pax.app import open_stock_agent
from pydantic_ai_pax.cli.install import agent_name, command_name
from pydantic_ai_pax.cli.self_update import installed
from pydantic_ai_pax.config.settings_store import SettingsStore
from pydantic_ai_pax.models.chains import chain_name
from pydantic_ai_pax.runtime.session import local_workspace
from pydantic_ai_pax.runtime.workspace_trust import WorkspaceTrust, undecided_notice

TERMINAL_AUTH_ID = 'terminal'
"""The id of the one authentication method `pax acp` offers: `--login`, run by the client in a terminal."""

TERMINAL_AUTH_ARGS = ['--login']
"""What the client adds to the command it starts `pax acp` with.

ACP's auth-methods RFD and Zed append it, giving `pax acp --login`; the ACP Registry's docs say it replaces the
arguments, giving `pax --login`. Both sign in and exit, as the RFD asks.
"""


class PaxACPAgent(PydanticAIACPAgent[None, str]):
    """Harness's ACP adapter, offering Terminal Auth to a client that supports it.

    The client runs `pax acp --login` (or `pax --login`) in a terminal: the sign-in picker, which exits when done.
    Only the sign-ins kept with your credentials reach `open_stock_agent`'s models: `openai-codex`,
    `github-copilot`, and `PROVIDER@PROFILE` for `PROVIDER@PROFILE:MODEL`. A `/keys` entry reaches a model only
    through `/model settings`, in the settings database `open_stock_agent` does not read, so it is not offered.
    `authenticate` stays harness's no-op: credentials are read when a turn runs.
    """

    async def initialize(
        self,
        protocol_version: int,
        client_capabilities: schema.ClientCapabilities | None = None,
        client_info: schema.Implementation | None = None,
        **kwargs: object,
    ) -> schema.InitializeResponse:
        response = await super().initialize(protocol_version, client_capabilities, client_info, **kwargs)
        if not _runs_terminal_auth(client_capabilities):
            return response
        name = command_name()
        method = schema.TerminalAuthMethod(
            type='terminal',
            id=TERMINAL_AUTH_ID,
            name=f'Sign in with {name}',
            description=(
                f'Runs {name} --login to sign in to openai-codex or github-copilot, then exits. For an API key '
                f'used as PROVIDER@PROFILE:MODEL, run {name} --login PROVIDER@PROFILE in a terminal.'
            ),
            args=TERMINAL_AUTH_ARGS,
        )
        return response.model_copy(update={'auth_methods': [method]})


def _runs_terminal_auth(capabilities: schema.ClientCapabilities | None) -> bool:
    """Whether the client can run a terminal authentication method, so the agent may offer one.

    ACP's `auth.terminal` says so; clients from before it, and the ACP Registry's validator, set
    `_meta['terminal-auth']` instead.
    """
    if capabilities is None:
        return False
    if isinstance(capabilities.auth, schema.AuthCapabilities) and capabilities.auth.terminal:
        return True
    return (capabilities.field_meta or {}).get('terminal-auth') is True


async def _session_config(session: ACPSession, *, store: SettingsStore) -> ACPSessionConfig[None]:
    """Root a session's tools at the folder the client opened, with the trust you gave that folder before.

    Pax does not put its trust question to an ACP client, so, as with `pax -p`, a folder you never decided about
    stays untrusted, and stderr says so. The MCP servers a client offers are not connected yet; stderr names them.
    """
    folder = Path(session.cwd)
    trust = await to_thread.run_sync(lambda: WorkspaceTrust.saved(store, folder))
    if (notice := undecided_notice(trust)) is not None:
        print(notice, file=sys.stderr)
    if session.mcp_servers:
        names = ', '.join(server.name for server in session.mcp_servers)
        print(f'The MCP servers the client offered are not connected: {names}.', file=sys.stderr)
    # With nothing configured beside it, this is the folder's `LocalWorkspace`, which replaces the launch directory's.
    workspace: AgentCapability[None] | None = local_workspace([], folder, authority=trust.authority)
    # Cannot fail: with `configured` empty, `local_workspace` always returns a `LocalWorkspace` (a `WindowsWorkspace`
    # on Windows), never `None` or a capability function. The assert only narrows the declared return type.
    assert workspace is not None and not callable(workspace)
    return ACPSessionConfig(deps=None, capabilities=[workspace])


def _nonempty_str(args: Mapping[str, object], key: str) -> str | None:
    value = args.get(key)
    return value if isinstance(value, str) and value else None


def _present_pax_tool(call: ToolCallPart) -> ToolCallPresentation | None:
    """Present Coder's `shell`, `grep`, and `list_files` calls as ACP execute/search cards."""
    args = call.args_as_dict()
    if call.tool_name == 'shell':
        return ToolCallPresentation(kind='execute') if _nonempty_str(args, 'command') is not None else None
    if call.tool_name == 'grep':
        if _nonempty_str(args, 'pattern') is None:
            return None
    elif call.tool_name != 'list_files':
        return None
    path = _nonempty_str(args, 'path')
    locations = (schema.ToolCallLocation(path=path),) if path is not None else ()
    return ToolCallPresentation(kind='search', locations=locations)


_PROMPT_CAPABILITIES = schema.PromptCapabilities(embedded_context=True)
_TOOL_PRESENTER = chain_presenters(_present_pax_tool, default_coding_presenter)


async def _advertised_models(model: Model | str | None, *, store: SettingsStore) -> tuple[str, ...] | None:
    """Selectable models for ACP's `model` config option: the configured model first, then saved non-chain models."""
    if isinstance(model, Model):
        return None
    saved = await to_thread.run_sync(store.models)
    candidates = (model, *saved) if model is not None else saved
    advertised = tuple(dict.fromkeys(name for name in candidates if chain_name(name) is None))
    return advertised or None


@asynccontextmanager
async def open_acp_agent(
    *, workspace: Path, model: Model | str | None, store: SettingsStore, usage_limits: UsageLimits
) -> AsyncGenerator[PaxACPAgent]:
    """The ACP adapter over the stock agent, open until the context exits.

    `workspace` is where `pax acp` started; each session replaces it with the folder the client opens.

    Every file write and shell command is held for approval, which the adapter asks the client for. `sub_agents`
    is off: a delegated task cannot pass an approval up to the client yet
    (https://github.com/pydantic/pydantic-ai/issues/4302).
    """
    models = await _advertised_models(model, store=store)
    async with open_stock_agent(
        workspace=workspace,
        model=model,
        capabilities=[Permissions[None]('read-only')],
        plugin_settings={'coder': {'sub_agents': False}},
    ) as agent:
        yield PaxACPAgent(
            agent,
            # The agent's identity, which a distribution of Pax replaces; the command that opens it may differ.
            name=agent_name(),
            version=installed().version,
            session_config=lambda session: _session_config(session, store=store),
            prompt_capabilities=_PROMPT_CAPABILITIES,
            tool_presenter=_TOOL_PRESENTER,
            models=models,
            usage_limits=usage_limits,
        )


async def serve_acp(
    *, workspace: Path, model: Model | str | None, store: SettingsStore, usage_limits: UsageLimits
) -> None:
    """Serve the stock agent over ACP on stdin and stdout until the client disconnects."""
    async with open_acp_agent(workspace=workspace, model=model, store=store, usage_limits=usage_limits) as adapter:
        # `session/close` is still unstable in the ACP SDK, whose router rejects it without this, as harness's does.
        await acp.run_agent(adapter, use_unstable_protocol=True)
