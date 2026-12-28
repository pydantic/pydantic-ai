"""A plugin that names its hosted MCP server (`Plugin._mcp_server`) loses its tools, not the prompt, when it fails."""

import importlib
import io
from collections.abc import Sequence
from dataclasses import dataclass
from typing import ClassVar, Self

import pytest
from rich.console import Console

from pydantic_ai import Agent, RunContext, UserError
from pydantic_ai.capabilities import AbstractCapability, AgentCapability
from pydantic_ai.mcp import MCPError
from pydantic_ai.messages import ModelMessage, ModelResponse, TextPart, ToolCallPart, ToolReturnPart
from pydantic_ai.models.function import AgentInfo, FunctionModel
from pydantic_ai.models.test import TestModel
from pydantic_ai.toolsets import AbstractToolset, AgentToolset, FunctionToolset
from pydantic_ai_pax import DEFAULT_PLUGINS
from pydantic_ai_pax.commands import Commands
from pydantic_ai_pax.config import PluginSettings
from pydantic_ai_pax.config.settings_store import SettingsStore
from pydantic_ai_pax.plugins import Plugin, SessionStart
from pydantic_ai_pax.plugins.loader import PluginLoader
from pydantic_ai_pax.runtime.server_failures import ServerFailures, ToleratedServer

WARNING = (
    "Flaky tools are off for this prompt: couldn't connect to Flaky's MCP server "
    '(MCPError: Server returned an error response (code: -32603)). Pax connects again on your next prompt.'
)


class FlakyToolset(FunctionToolset[None]):
    """A hosted MCP server's tools, whose connection fails while `Flaky.down` is set."""

    async def __aenter__(self) -> Self:
        if Flaky.down:
            raise MCPError('Server returned an error response', code=-32603)
        return await super().__aenter__()


@dataclass(kw_only=True)
class Flaky(AbstractCapability[None]):
    """A deferred capability on a hosted MCP server, as the built-in integrations bind."""

    id: str | None = 'flaky'
    description: str | None = 'Flaky tools.'
    defer_loading: bool = True
    down: ClassVar[bool] = False

    def get_toolset(self) -> AbstractToolset[None]:
        toolset = FlakyToolset()

        # Only listed: the tests read which tools a request offers.
        @toolset.tool_plain
        def flaky_ping() -> str:  # pragma: no cover
            return 'pong'

        return toolset


@dataclass(kw_only=True)
class FlakyFunction(AbstractCapability[None]):
    """`Flaky`, contributing its toolset as a function of the run context."""

    id: str | None = 'flaky'
    description: str | None = 'Flaky tools.'
    defer_loading: bool = True

    def get_toolset(self) -> AgentToolset[None]:
        def build(ctx: RunContext[None]) -> AbstractToolset[None]:
            return Flaky().get_toolset()

        return build


@dataclass
class Toolless(AbstractCapability[None]):
    """A capability with no toolset."""


class FlakyServer(Plugin):
    """Names its server and binds the capability itself."""

    _mcp_server = 'Flaky'

    def get_capabilities(self) -> Sequence[AgentCapability[None]]:
        return (Flaky(),)


class FlakyPerRun(Plugin):
    """Names its server and builds the capability for each run."""

    _mcp_server = 'Flaky'

    def get_capabilities(self) -> Sequence[AgentCapability[None]]:
        def flaky(ctx: RunContext[None]) -> Flaky:
            return Flaky()

        return (flaky,)


class FlakyFunctionServer(Plugin):
    """Names its server, whose capability builds its toolset with a function."""

    _mcp_server = 'Flaky'

    def get_capabilities(self) -> Sequence[AgentCapability[None]]:
        return (FlakyFunction(),)


class SignedOut(Plugin):
    """Names its server, and builds no capability for a run, as a signed-out integration does."""

    _mcp_server = 'Flaky'

    def get_capabilities(self) -> Sequence[AgentCapability[None]]:
        def signed_out(ctx: RunContext[None]) -> Flaky | None:
            return None

        return (signed_out,)


class Unflagged(Plugin):
    """Binds the same capability without naming its server."""

    def get_capabilities(self) -> Sequence[AgentCapability[None]]:
        return (Flaky(),)


async def loaded(factory: str) -> tuple[PluginLoader[None], io.StringIO]:
    output = io.StringIO()
    loader: PluginLoader[None] = PluginLoader(
        store=SettingsStore(),
        console=Console(file=output, width=200, color_system=None),
        commands=Commands(),
        session_start=lambda: SessionStart(agent=Agent(TestModel())),
        builtin=(PluginSettings(id='flaky_plugin', factory=f'tests.pax.test_server_failures:{factory}'),),
    )
    await loader.load_all()
    return loader, output


def load_flaky(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
    if not any(isinstance(part, ToolReturnPart) for part in messages[-1].parts):
        return ModelResponse(parts=[ToolCallPart('load_capability', {'id': 'flaky'})])
    return ModelResponse(parts=[TextPart('loaded')])


def flaky_tools(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
    names = [tool.name for tool in info.function_tools if tool.name.startswith('flaky_')]
    return ModelResponse(parts=[TextPart(', '.join(names) or 'none')])


@pytest.mark.parametrize('factory', ['FlakyServer', 'FlakyPerRun', 'FlakyFunctionServer'])
async def test_a_failing_server_costs_later_prompts_its_tools_with_one_warning(
    monkeypatch: pytest.MonkeyPatch, factory: str
) -> None:
    loader, output = await loaded(factory)
    bound = loader.run_capabilities()
    assert all(a is b for a, b in zip(bound, loader.run_capabilities(), strict=True)), 'a run snapshot keeps identity'
    agent = Agent(FunctionModel(load_flaky), deps_type=type(None), capabilities=bound)
    history = (await agent.run('Load the flaky tools.')).all_messages()

    async def prompt() -> str:
        nonlocal history
        result = await agent.run('Which tools?', message_history=history, model=FunctionModel(flaky_tools))
        history = result.all_messages()
        return result.output

    monkeypatch.setattr(Flaky, 'down', True)
    assert await prompt() == 'none'
    assert await prompt() == 'none'
    assert output.getvalue().splitlines() == [WARNING]
    monkeypatch.setattr(Flaky, 'down', False)
    assert await prompt() == 'flaky_ping'
    monkeypatch.setattr(Flaky, 'down', True)
    assert await prompt() == 'none'
    assert output.getvalue().splitlines() == [WARNING, WARNING], 'it warns again once it connected in between'


def test_a_failure_the_user_must_fix_promises_no_reconnect() -> None:
    """A `UserError`, as an expired sign-in raises while the toolset connects, says what to do; retrying won't help.

    Not a VCR test: no model request is made; what's pinned is the warning's wording.
    """
    warnings: list[str] = []
    failures = ServerFailures('Flaky', warn=warnings.append)
    failures.report(UserError('Sign in to Flaky again with `/login flaky`.'))
    assert warnings == [
        "Flaky tools are off for this prompt: couldn't connect to Flaky's MCP server "
        '(UserError: Sign in to Flaky again with `/login flaky`).'
    ], 'the message ends the parenthesis without its own period'


def test_a_capability_without_a_toolset_has_none_to_tolerate() -> None:
    """Not a VCR test: no model request is made, and no hosted-MCP built-in contributes a toolset-less capability."""
    warnings: list[str] = []
    tolerated = ServerFailures('Flaky', warn=warnings.append).tolerate(Toolless())
    assert isinstance(tolerated, ToleratedServer)
    assert tolerated.get_toolset() is None
    assert warnings == []


async def test_a_run_its_plugin_builds_no_capability_for_goes_on_without_a_warning() -> None:
    """Not a VCR test: a function model reads which tools the run offers; no provider is involved."""
    loader, output = await loaded('SignedOut')
    agent = Agent(FunctionModel(flaky_tools), deps_type=type(None), capabilities=loader.run_capabilities())
    assert (await agent.run('Which tools?')).output == 'none'
    assert output.getvalue() == ''


async def test_a_plugin_that_names_no_server_is_bound_as_it_is() -> None:
    """Not a VCR test: what's pinned is how the loader binds the capabilities, before any model request."""
    loader, _ = await loaded('Unflagged')
    assert loader.run_capabilities() == loader.capabilities()


def test_every_hosted_mcp_builtin_names_its_server() -> None:
    """Not a VCR test: reads each built-in's declaration. One that drops `_mcp_server` fails every later prompt again."""
    named: dict[str, str] = {}
    for declaration in DEFAULT_PLUGINS:
        module = importlib.import_module(declaration.factory.partition(':')[0])
        for value in vars(module).values():
            if (
                isinstance(value, type)
                and issubclass(value, Plugin)
                and value.__module__ == module.__name__
                and (server := value._mcp_server) is not None  # pyright: ignore[reportPrivateUsage]
            ):
                named[module.__name__.rpartition('.')[2]] = server
    assert named == {
        'day_ai': 'Day AI',
        'github': 'GitHub',
        'google_workspace': 'Google Workspace',
        'grain': 'Grain',
        'linear': 'Linear',
        'logfire_mcp': 'Logfire',
        'notion': 'Notion',
        'ordinal': 'Ordinal',
        'posthog': 'PostHog',
        'pylon': 'Pylon',
        'slack': 'Slack',
    }
