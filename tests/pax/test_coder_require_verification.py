"""The `coder` plugin's opt-in `require_verification` setting, over harness `RequireVerification`."""

import io
from collections.abc import AsyncIterator, Sequence
from pathlib import Path

import pytest
from pydantic import JsonValue
from rich.console import Console

from pydantic_ai import Agent
from pydantic_ai.capabilities import AgentCapability
from pydantic_ai.messages import ModelMessage, ModelRequest, ModelResponse, TextPart, ToolCallPart
from pydantic_ai.models.function import AgentInfo, DeltaToolCall, DeltaToolCalls, FunctionModel
from pydantic_ai.models.test import TestModel
from pydantic_ai.usage import UsageLimits
from pydantic_ai_harness.coder import Coder
from pydantic_ai_harness.require_verification import (
    DEFAULT_REQUIRE_VERIFICATION_INSTRUCTIONS,
    RequireVerification,
    VerificationRequiredPart,
)
from pydantic_ai_harness.wrap_up_at_limits import wrapped_up_by
from pydantic_ai_pax import Session
from pydantic_ai_pax.app import DEFAULT_PLUGINS, create_stock_agent
from pydantic_ai_pax.builtin_plugins.coder import CoderPlugin, CoderSettings, CoderSource
from pydantic_ai_pax.commands import Commands
from pydantic_ai_pax.config import PluginSettings
from pydantic_ai_pax.config.settings_store import SettingsStore
from pydantic_ai_pax.plugins import PluginHost, SessionStart, collect
from pydantic_ai_pax.plugins.loader import PluginLoader

Step = ToolCallPart | str
"""What the model does in one response: call a tool, or answer."""

WRITE = ToolCallPart('write_file', {'path': 'app.py', 'content': 'x = 1\n'})


def check(passes: bool = True) -> ToolCallPart:
    """A verification command: a stand-in `pytest` in the workspace that passes or fails."""
    return ToolCallPart('shell', {'command': f'{"ok" if passes else "bad"}/pytest -q'})


def coder_capabilities(**settings: JsonValue) -> list[AgentCapability[None]]:
    """What the `coder` plugin binds with `settings`, without skills or delegation."""
    host = PluginHost[None](
        name='coder',
        console=Console(file=io.StringIO()),
        settings={'repo_context': False, 'sub_agents': False, 'skill_folders': [], **settings},
    )
    return list(collect(CoderPlugin[None].from_host(host)).capabilities)


def scripted(steps: Sequence[Step]) -> FunctionModel:
    """A model that takes `steps` in order, one per response of the session."""

    async def stream(messages: list[ModelMessage], info: AgentInfo) -> AsyncIterator[DeltaToolCalls | str]:
        step = steps[sum(isinstance(message, ModelResponse) for message in messages)]
        if isinstance(step, str):
            yield step
        else:
            yield {0: DeltaToolCall(name=step.tool_name, json_args=step.args_as_json_str())}

    return FunctionModel(stream_function=stream)


def redirects(messages: Sequence[ModelMessage]) -> list[list[str]]:
    """The verification instructions each model request carried, one list per request."""
    requests: list[list[str]] = [[]]
    for message in messages:
        if isinstance(message, ModelResponse):
            requests.append([])
        else:
            requests[-1].extend(
                str(part.content) for part in message.parts if isinstance(part, VerificationRequiredPart)
            )
    return requests[:-1]


def answer(messages: Sequence[ModelMessage]) -> str:
    """The text of the conversation's last response."""
    last = messages[-1]
    assert isinstance(last, ModelResponse)
    return ''.join(part.content for part in last.parts if isinstance(part, TextPart))


@pytest.fixture
def workspace(tmp_path: Path) -> Path:
    """A project with a stand-in `pytest` that passes (`ok/`) and one that fails (`bad/`)."""
    for folder, status in (('ok', 0), ('bad', 1)):
        script = tmp_path / folder / 'pytest'
        script.parent.mkdir()
        script.write_text(f'#!/bin/sh\nexit {status}\n')
        script.chmod(0o755)
    return tmp_path


def session(
    workspace: Path,
    steps: Sequence[Step],
    plugins: Sequence[AgentCapability[None]],
    *,
    usage_limits: UsageLimits | None = None,
) -> Session[None, str]:
    return Session(
        create_stock_agent(scripted(steps)),
        deps=None,
        workspace=workspace,
        plugins=list(plugins),
        usage_limits=usage_limits,
    )


def test_off_by_default_binds_require_verification_only_when_enabled() -> None:
    assert CoderSettings().require_verification is False
    default = coder_capabilities()
    assert any(isinstance(capability, Coder) for capability in default)
    assert not any(isinstance(capability, RequireVerification) for capability in default)
    enabled = coder_capabilities(require_verification=True)
    assert [type(capability) for capability in enabled] == [
        *(type(capability) for capability in default),
        RequireVerification,
    ]


@pytest.mark.parametrize('enabled', [False, True])
async def test_an_unverified_edit_is_sent_back_to_verify(workspace: Path, enabled: bool) -> None:
    """With the setting on, an answer after an edit gets the harness's instruction; a passing check then ends it."""
    conversation = session(
        workspace, [WRITE, 'Done.', check(), 'Verified.'], coder_capabilities(require_verification=enabled)
    )
    await conversation.prompt('set x')
    assert (workspace / 'app.py').read_text() == 'x = 1\n'
    if enabled:
        assert redirects(conversation.messages) == [[], [], [DEFAULT_REQUIRE_VERIFICATION_INSTRUCTIONS], []]
        assert answer(conversation.messages) == 'Verified.'
    else:
        assert redirects(conversation.messages) == [[], []]
        assert answer(conversation.messages) == 'Done.'


async def test_a_check_after_the_edit_finishes_normally(workspace: Path) -> None:
    conversation = session(workspace, [WRITE, check(), 'Done.'], coder_capabilities(require_verification=True))
    await conversation.prompt('set x and test it')
    assert redirects(conversation.messages) == [[], [], []]
    assert answer(conversation.messages) == 'Done.'


async def test_a_turn_without_edits_is_not_sent_back(workspace: Path) -> None:
    read = ToolCallPart('read_file', {'path': 'ok/pytest'})
    conversation = session(workspace, [read, 'It exits 0.'], coder_capabilities(require_verification=True))
    await conversation.prompt('what does it do?')
    assert redirects(conversation.messages) == [[], []]
    assert answer(conversation.messages) == 'It exits 0.'


async def test_a_turn_that_cannot_verify_still_ends_with_its_answer(workspace: Path) -> None:
    """Redirects are new requests, not output retries: two failed checks end the turn with the model's answer."""
    steps = [WRITE, 'Done.', check(passes=False), 'Tests fail.', check(passes=False), 'Tests still fail.', 'Hi.']
    conversation = session(workspace, steps, coder_capabilities(require_verification=True))
    await conversation.prompt('set x')
    instruction = [DEFAULT_REQUIRE_VERIFICATION_INSTRUCTIONS]
    assert redirects(conversation.messages) == [[], [], instruction, [], instruction, []]
    assert answer(conversation.messages) == 'Tests still fail.'
    # The next turn starts with no edits, so its answer ends it.
    await conversation.prompt('thanks')
    assert answer(conversation.messages) == 'Hi.'
    assert sum(isinstance(message, ModelRequest) for message in conversation.messages) == 7


async def test_shell_commands_inside_run_code_count(workspace: Path) -> None:
    """With code mode, a `shell` edit and a `shell` check called from `run_code` count like direct calls."""
    pytest.importorskip('pydantic_monty')
    from pydantic_ai_pax.runtime.speculation import SpeculationCounters
    from pydantic_ai_pax.runtime.speculative_mode import speculative_capabilities

    capabilities = coder_capabilities(require_verification=True)
    plugins = [*capabilities, *speculative_capabilities(SpeculationCounters(), capabilities, speculate=False)]
    edit = ToolCallPart('run_code', {'code': 'await shell(command="echo x = 1 > app.py")'})
    test = ToolCallPart('run_code', {'code': 'await shell(command="ok/pytest -q")'})
    conversation = session(workspace, [edit, 'Done.', test, 'Verified.'], plugins)
    await conversation.prompt('set x')
    assert (workspace / 'app.py').read_text() == 'x = 1\n'
    assert redirects(conversation.messages) == [[], [], [DEFAULT_REQUIRE_VERIFICATION_INSTRUCTIONS], []]
    assert answer(conversation.messages) == 'Verified.'


def test_the_menu_saves_the_setting() -> None:
    saved: list[dict[str, JsonValue]] = []
    host = PluginHost[object](
        name='coder', console=Console(file=io.StringIO()), settings={}, save_settings=saved.append
    )
    source = CoderSource(host)
    row = next(row for row in source.rows() if row.key == 'require_verification')
    assert (row.label, source.current(row)) == ('Require verification', 'false')
    assert source.apply(row, 'true') == 'Saved Require verification.'
    assert saved == [{'require_verification': True}]
    assert source.current(row) == 'true'


async def test_wrap_up_at_request_limit_ends_with_its_answer(workspace: Path) -> None:
    """At `request_limit`, `WrapUpAtLimits` ends the turn with its answer instead of raising after a redirect."""
    conversation = session(
        workspace,
        [WRITE, 'Out of requests before verifying.'],
        coder_capabilities(require_verification=True),
        usage_limits=UsageLimits(request_limit=2),
    )
    await conversation.prompt('set x')
    assert (workspace / 'app.py').read_text() == 'x = 1\n'
    assert wrapped_up_by(conversation.messages) == 'request_limit'
    assert redirects(conversation.messages) == [[], []]
    assert answer(conversation.messages) == 'Out of requests before verifying.'


@pytest.mark.parametrize(
    'factory',
    [
        'pydantic_ai_harness.require_verification:RequireVerification',
        'pydantic_ai_harness:RequireVerification',
    ],
)
async def test_separate_require_verification_plugin_is_included_while_enabled(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, factory: str
) -> None:
    """A standalone `RequireVerification` plugin stays off while `coder` binds it, and returns when off."""
    store = SettingsStore(tmp_path / 'settings.db')
    store.save_plugin(PluginSettings(id='verify', factory=factory))
    coder = next(plugin for plugin in DEFAULT_PLUGINS if plugin.id == 'coder')
    plugins: PluginLoader[None] = PluginLoader(
        store=store,
        console=Console(file=io.StringIO()),
        commands=Commands(),
        session_start=lambda: SessionStart(agent=Agent(TestModel()), settings=store.load()),
        builtin=(coder.model_copy(update={'settings': {**coder.settings, 'skill_folders': []}}),),
    )

    def configure_verification(enabled: bool) -> None:
        loaded = plugins.entries()[0].loaded
        assert loaded is not None

        async def save() -> str:
            loaded.host.save_settings(CoderSettings(skill_folders=[], require_verification=enabled))
            return 'saved'

        monkeypatch.setattr(loaded.plugin, 'configure', save)

    try:
        await plugins.load_all()
        assert [entry.state for entry in plugins.entries()] == ['enabled, loaded', 'enabled, loaded']

        configure_verification(True)
        await plugins.configure('coder')
        assert plugins.entries()[1].state == 'included in coder'

        configure_verification(False)
        await plugins.configure('coder')
        assert plugins.entries()[1].state == 'enabled, loaded'
    finally:
        await plugins.close('exit')
