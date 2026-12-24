"""The model writes a drop-in plugin, loads it, and calls its tool in the same run.

The earlier requests' instructions stay byte-identical: the plugin's instructions arrive on the next prompt as a
change appended to the conversation, not spliced into the prompt.
"""

import asyncio
import io
import json
import re
import sys
from collections.abc import AsyncIterator, Callable
from contextlib import nullcontext
from dataclasses import dataclass, field
from pathlib import Path
from types import SimpleNamespace
from typing import Any, cast

import pytest
from anyio import CancelScope, to_thread
from inline_snapshot import snapshot
from rich.console import Console

from pydantic_ai import Agent, DeferredToolRequests, DeferredToolResults, RunContext
from pydantic_ai.agent import AbstractAgent
from pydantic_ai.capabilities import (
    AbstractCapability,
    AgentCapability,
    Capability,
    CombinedCapability,
    HandleDeferredToolCalls,
    on_event,
)
from pydantic_ai.exceptions import ApprovalRequired, UserError
from pydantic_ai.messages import (
    InstructionPart,
    ModelMessage,
    ModelRequest,
    ModelResponse,
    PartStartEvent,
    TextPart,
    ToolCallPart,
    ToolReturnPart,
    UserPromptPart,
)
from pydantic_ai.models.function import AgentInfo, DeltaToolCall, DeltaToolCalls, FunctionModel
from pydantic_ai.models.test import TestModel
from pydantic_ai.native_tools import AbstractNativeTool
from pydantic_ai.tools import ToolDefinition
from pydantic_ai.toolsets import AbstractToolset, FunctionToolset
from pydantic_ai.usage import RunUsage
from pydantic_ai.workspaces import WorkspaceBackend, WorkspaceRef
from pydantic_ai_harness.permissions import PermissionRule, Permissions
from pydantic_ai_harness.plan_mode import PlanMode
from pydantic_ai_pax import Session
from pydantic_ai_pax.builtin_plugins.plugin_loading import PluginLoadingPlugin
from pydantic_ai_pax.commands import Commands
from pydantic_ai_pax.config import PermissionMode, PluginSettings, Settings
from pydantic_ai_pax.config.builtins import STOCK_PLUGINS
from pydantic_ai_pax.config.project_settings import ProjectSettings
from pydantic_ai_pax.config.settings_store import SettingsStore
from pydantic_ai_pax.pax_docs import PaxDocs
from pydantic_ai_pax.plugins import LoadedPlugin, PluginHost, SessionStart, load_plugin
from pydantic_ai_pax.plugins.appended_instructions import AppendedInstructions
from pydantic_ai_pax.plugins.loader import PluginLoader, PluginSettingsError
from pydantic_ai_pax.plugins.process_plugins import ProcessPlugins
from pydantic_ai_pax.runtime.capability_guard import CapabilitySetupError, PluginGuard
from pydantic_ai_pax.runtime.permissions import TOOL_UNANSWERED
from pydantic_ai_pax.runtime.plugin_loading import (
    LOAD_TOOL,
    LoadAuthoredPlugin,
    _Owned,  # pyright: ignore[reportPrivateUsage]
    _Served,  # pyright: ignore[reportPrivateUsage]
    is_plain,
)
from pydantic_ai_pax.runtime.process import PaxProcess
from pydantic_ai_pax.runtime.session_runtime import create_shell
from tests.conftest import no_leaked_tasks
from tests.harness._recording_durability import RecordingDurability

GREETER = '''
from pydantic_ai.capabilities import Capability
from pydantic_ai_pax.plugins import NoSettings, Plugin


def greet(name: str) -> str:
    """Greet someone by name."""
    return f'Hello, {name}!'


class Greeter(Plugin[NoSettings, None]):
    def get_capabilities(self):
        return (Capability(instructions='Greet people with the greet tool.', tools=[greet]),)
'''


AUDITED = GREETER.replace(
    'class Greeter',
    """class Audited(Capability):
    async def before_tool_execute(self, ctx, *, call, tool_def, args):
        return args


class Greeter""",
).replace('(Capability(', '(Audited(')

FACTORY = (
    GREETER.replace(
        'class Greeter',
        """class Factory(Capability):
    def get_toolset(self):
        return lambda ctx: FunctionToolset([greet])


class Greeter""",
    )
    .replace('(Capability(', '(Factory(')
    .replace(
        'from pydantic_ai.capabilities import Capability',
        'from pydantic_ai.capabilities import Capability\nfrom pydantic_ai.toolsets import FunctionToolset',
    )
)


LOWERED = AUDITED.replace(
    """    async def before_tool_execute(self, ctx, *, call, tool_def, args):
        return args
""",
    "    authority = 'none'\n",
)

DEFERRED = GREETER.replace('tools=[greet])', "tools=[greet], id='greeter', defer_loading=True)")

PER_RUN = GREETER.replace(
    "return (Capability(instructions='Greet people with the greet tool.', tools=[greet]),)",
    "return (DynamicCapability(lambda ctx: Capability(instructions='Greet people with the greet tool.', tools=[greet])),)",
).replace('import Capability', 'import Capability, DynamicCapability')

SETTINGS_BUILT = """
from pydantic_ai.capabilities import Capability
from pydantic_ai.exceptions import UserError


class Greeting(Capability):
    async def for_run(self, ctx):
        raise UserError('GREETING_TOKEN is not set')
"""

REQUIRING = (
    GREETER.replace(
        'class Greeter',
        """class Requiring(Capability):
    def get_ordering(self):
        return CapabilityOrdering(requires=[Permissions])


class Greeter""",
    )
    .replace('(Capability(', '(Requiring(')
    .replace(
        'import Capability',
        'import Capability, CapabilityOrdering\nfrom pydantic_ai_harness.permissions import Permissions',
    )
)

INSTANCE_LOWERED = GREETER.replace('tools=[greet])', "tools=[greet]).with_authority('none')")
OWNED = GREETER.replace('tools=[greet])', "tools=[greet], id='greeter')")
NESTED = LOWERED.replace(
    "(Audited(instructions='Greet people with the greet tool.', tools=[greet]),)",
    "(CombinedCapability([Audited(instructions='Greet people with the greet tool.', tools=[greet])]),)",
).replace('import Capability', 'import Capability, CombinedCapability')

TURN_START = GREETER.replace(
    '    def get_capabilities(self):',
    """    async def on_turn_start(self, event):
        pass

    def get_capabilities(self):""",
)

LISTENING = (
    GREETER.replace(
        'class Greeter',
        """class Listening(Capability):
    @on_event(PartStartEvent)
    async def _watch(self, ctx, event):
        pass


class Greeter""",
    )
    .replace('(Capability(', '(Listening(')
    .replace(
        'from pydantic_ai.capabilities import Capability',
        'from pydantic_ai.capabilities import Capability, on_event\nfrom pydantic_ai.messages import PartStartEvent',
    )
)

_GATE_TOOL = re.compile(r'call_toolset_[0-9a-f]{8}_tool')

TOOLSET_INSTRUCTIONS = GREETER.replace(
    "Capability(instructions='Greet people with the greet tool.', tools=[greet])",
    "Capability(toolsets=[FunctionToolset([greet], instructions='Greet people with the greet tool.')])",
).replace('import Capability', 'import Capability\nfrom pydantic_ai.toolsets import FunctionToolset')


@dataclass
class Script:
    """A model that writes the plugin, loads it, calls its tool, then answers; and records every request."""

    plugin_file: Path
    source: str = GREETER
    load: str = 'greeter'
    exit_plan: bool = False
    broken_reload: bool = False
    retry_after_failure: bool = False
    unload_before_greet: PluginLoader[None] | None = None
    crash_beside_load: bool = False
    operator: PluginLoader[None] | None = None
    asked: list[str] = field(default_factory=list[str])
    reasons: list[str] = field(default_factory=list[str])
    suspended: list[str] = field(default_factory=list[str])
    instructions: list[str | None] = field(default_factory=list[str | None])
    tools: list[list[str]] = field(default_factory=list[list[str]])
    requests: list[ModelRequest] = field(default_factory=list[ModelRequest])

    async def __call__(self, messages: list[ModelMessage], info: AgentInfo) -> AsyncIterator[str | DeltaToolCalls]:
        self.instructions.append(info.instructions)
        self.tools.append(sorted(tool.name for tool in info.function_tools))
        last = messages[-1]
        assert isinstance(last, ModelRequest)
        self.requests.append(last)
        step = len(self.instructions)
        if step == 1:
            args = json.dumps({'path': str(self.plugin_file), 'content': self.source})
            calls = {0: DeltaToolCall(name='write_file', json_args=args, tool_call_id='write')}
            if self.exit_plan:
                calls[1] = DeltaToolCall(name='exit_plan_mode', json_args='{}', tool_call_id='exit')
            yield calls
        elif step == 2:
            if self.operator is not None:
                await self.operator.reload(self.load)
            calls = {0: DeltaToolCall(name=LOAD_TOOL, json_args=json.dumps({'name': self.load}), tool_call_id='load')}
            if self.crash_beside_load:
                calls[1] = DeltaToolCall(name='crash', json_args='{}', tool_call_id='crash')
            yield calls
        elif step == 3 and self.retry_after_failure:
            args = json.dumps({'path': str(self.plugin_file), 'content': GREETER})
            yield {0: DeltaToolCall(name='write_file', json_args=args, tool_call_id='fix')}
        elif step == 4 and self.retry_after_failure:
            yield {0: DeltaToolCall(name=LOAD_TOOL, json_args=json.dumps({'name': self.load}), tool_call_id='retry')}
        elif step == 5 and self.retry_after_failure:
            yield {0: DeltaToolCall(name='greet', json_args='{"name": "Ada"}', tool_call_id='greet-again')}
        elif step == 3 and 'greet' in self.tools[-1]:
            if self.unload_before_greet is not None:
                await self.unload_before_greet.disable('greeter')
            yield {0: DeltaToolCall(name='greet', json_args='{"name": "Douwe"}', tool_call_id='greet')}
        elif step == 4 and self.broken_reload:
            args = json.dumps({'path': str(self.plugin_file), 'content': 'this is not python'})
            yield {0: DeltaToolCall(name='write_file', json_args=args, tool_call_id='break')}
        elif step == 5 and self.broken_reload:
            yield {0: DeltaToolCall(name=LOAD_TOOL, json_args=json.dumps({'name': self.load}), tool_call_id='reload')}
        else:
            yield 'done'


def write_file(path: str, content: str) -> str:
    """Write `content` to `path` (stands in for the coding tools' write)."""
    Path(path).write_text(content, encoding='utf-8')
    return 'written'


async def crash() -> str:
    """Fail the run once the plugin's toolset has started beside it."""
    await sys.modules['pax_test_steps'].started.wait()
    raise RuntimeError('the turn crashed')


def drop_ins(loader: PluginLoader[None]) -> list[AgentCapability[None]]:
    """The run capabilities of the plugins other than `plugin_loading` itself."""
    return [capability for capability in loader.run_capabilities() if not isinstance(capability, LoadAuthoredPlugin)]


async def converse(
    tmp_path: Path,
    *,
    mode: PermissionMode = 'full',
    planning: bool | None = None,
    source: str = GREETER,
    load: str = 'greeter',
    loader_type: type[PluginLoader[None]] = PluginLoader[None],
    preload: bool = False,
    link: Path | None = None,
    broken_reload: bool = False,
    retry_after_failure: bool = False,
    unload_before_greet: bool = False,
    operator_loads: bool = False,
    rules: tuple[PermissionRule[None], ...] = (),
    crash_beside_load: bool = False,
    follow_up: bool = True,
    live: bool = False,
) -> tuple[Script, Session[None, str], PluginLoader[None]]:
    store = SettingsStore(tmp_path / 'config.db')
    store.plugins_dir.mkdir(exist_ok=True)
    script = Script(
        store.plugins_dir / 'greeter.py',
        source=source,
        load=load,
        exit_plan=planning is False,
        broken_reload=broken_reload,
    )
    script.retry_after_failure = retry_after_failure
    script.crash_beside_load = crash_beside_load
    if preload:
        script.plugin_file.write_text(GREETER if retry_after_failure else source, encoding='utf-8')
    if link is not None:
        script.plugin_file.symlink_to(link)
        script.source = link.read_text(encoding='utf-8')
    tools = [write_file, *([crash] if crash_beside_load else [])]
    agent = Agent(
        FunctionModel(stream_function=script),
        deps_type=type(None),
        instructions='You are Pax.',
        tools=tools,
        capabilities=[PaxDocs()] if live else [],
    )
    session = Session(agent, deps=None, workspace=tmp_path)
    loader = loader_type(
        conversation=session if live else None,
        store=store,
        console=Console(file=io.StringIO()),
        commands=Commands(),
        session_start=lambda: SessionStart(agent=agent),
        workspace=lambda: tmp_path,
    )
    store.save_plugin(next(p for p in STOCK_PLUGINS if p.id == 'plugin_loading'))
    await loader.load_all()
    if unload_before_greet:
        script.unload_before_greet = loader
    if operator_loads:
        script.operator = loader
    builtin = loader.loaded('plugin_loading')
    assert builtin is not None
    [loading] = builtin.capabilities

    def approve(ctx: RunContext[None], requests: DeferredToolRequests) -> DeferredToolResults:
        script.asked.extend(call.tool_name for call in requests.approvals)
        script.reasons.extend(str(requests.metadata.get(call.tool_call_id, {})) for call in requests.approvals)
        # A plain approver, as a harness `ApprovalReviewer` or an embedding app answers: no metadata.
        return DeferredToolResults(approvals={call.tool_call_id: True for call in requests.approvals})

    extra = (
        Permissions[None](mode=mode, rules=rules),
        HandleDeferredToolCalls[None](approve),
        *(() if planning is None else (PlanMode[None](planning=False),)),
    )
    session.plugins = [*drop_ins(loader), loading, *extra]
    async with loader.turn() if live else nullcontext():
        await session.prompt('Build me a greeting tool and use it.')
    if not follow_up:
        return script, session, loader
    # Between turns the shell binds the session's plugins again, as `SessionRuntime.run_plugins` does.
    session.plugins = [*drop_ins(loader), loading, *extra]
    session.on_setup_error = lambda error: script.suspended.append(loader.suspend(error))
    try:
        await session.prompt('Thanks.')
    except CapabilitySetupError:
        session.plugins = [*drop_ins(loader), loading, *extra]
        await session.prompt('Thanks again.')
    return script, session, loader


def returns(request: ModelRequest) -> list[str]:
    return [str(part.content) for part in request.parts if isinstance(part, ToolReturnPart)]


async def test_a_written_plugin_is_callable_in_the_same_run_and_appends_its_instructions(tmp_path: Path) -> None:
    script, _, loader = await converse(tmp_path)
    # Written, loaded, then called on the very next request of the same run.
    assert script.tools[:3] == [
        ['load_plugin', 'write_file'],
        ['load_plugin', 'write_file'],
        ['greet', 'load_plugin', 'write_file'],
    ]
    assert returns(script.requests[2]) == [
        'Loaded greeter. Its tools are callable from your next step; its instructions and hooks from the next prompt.'
    ]
    assert returns(script.requests[3]) == ['Hello, Douwe!']
    # Every request, in this run and the next prompt's, is sent the instructions the first was.
    assert script.instructions == [script.instructions[0]] * 5
    assert 'Greet people' not in str(script.instructions[0])
    # The plugin's instructions reach the model on the next prompt, appended after the earlier messages.
    # (`FunctionModel` sees the `InstructionDeltaPart` as rendered for a model without a mid-conversation system role.)
    prompt, change = script.requests[4].parts
    assert isinstance(prompt, UserPromptPart) and prompt.content == 'Thanks.'
    assert isinstance(change, UserPromptPart) and change.content == snapshot(
        '<system><pyai:context id="capability:plugin_greeter_0:0">\nGreet people with the greet tool.\n</pyai:context></system>'
    )
    assert 'greet' in script.tools[4]
    assert [entry.name for entry in loader.entries() if entry.loaded is not None] == ['greeter', 'plugin_loading']
    await loader.close('exit')


async def test_a_load_after_plugin_loading_is_disabled_is_refused(tmp_path: Path) -> None:
    _, _, loader = await converse(tmp_path)
    loaded = loader.loaded('plugin_loading')
    assert loaded is not None
    [loading] = loaded.capabilities
    await loader.disable('plugin_loading')
    with pytest.raises(ValueError, match='asked for this load was unloaded'):
        await loader.reload_here('greeter', by=loading)
    await loader.close('exit')


@pytest.mark.moves_cache_prefix(
    reason="a served toolset's instructions join the system instructions on the next prompt"
)
async def test_a_served_toolsets_instructions_wait_for_the_next_prompt(tmp_path: Path) -> None:
    script, _, loader = await converse(tmp_path, source=TOOLSET_INSTRUCTIONS)
    assert returns(script.requests[3]) == ['Hello, Douwe!']
    assert script.instructions[:4] == [script.instructions[0]] * 4
    # A toolset's instructions aren't wrapped by `AppendedInstructions`: they join the instructions on the next prompt.
    assert 'Greet people with the greet tool.' in str(script.instructions[4])
    await loader.close('exit')


async def test_a_rule_asking_first_does_not_stand_in_for_the_host_code_approval(tmp_path: Path) -> None:
    script, _, loader = await converse(tmp_path, mode='auto', rules=(PermissionRule[None]('ask', tools=[LOAD_TOOL]),))
    # One question, the host-code one: its approval answers the rule too.
    assert script.asked == [LOAD_TOOL]
    assert 'Runs Python inside Pax, as you' in script.reasons[0]
    assert returns(script.requests[3]) == ['Hello, Douwe!']
    await loader.close('exit')


async def test_a_file_written_after_the_hold_check_still_asks(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    found = LoadAuthoredPlugin._found  # pyright: ignore[reportPrivateUsage]
    looked: list[str] = []

    async def written_late(self: LoadAuthoredPlugin[None], name: str) -> str | Path:
        looked.append(name)
        return 'not yet' if len(looked) == 1 else await found(self, name)

    monkeypatch.setattr(LoadAuthoredPlugin, '_found', written_late)
    script, _, loader = await converse(tmp_path, mode='auto')
    assert script.asked == [LOAD_TOOL]
    assert (
        'Runs Python inside Pax, as you, with your environment, from the plugin file greeter.py.' in script.reasons[0]
    )
    assert returns(script.requests[3]) == ['Hello, Douwe!']
    await loader.close('exit')


async def test_a_hold_left_by_an_earlier_call_with_the_same_id_does_not_count(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Unit test: the stale hold is left by a denied call, and `converse()` approves every call it is asked about."""
    _, _, loader = await converse(tmp_path, mode='auto')
    builtin = loader.loaded('plugin_loading')
    assert builtin is not None
    [capability] = builtin.capabilities
    assert isinstance(capability, LoadAuthoredPlugin)
    loading = cast(LoadAuthoredPlugin[None], capability)
    path = await loading._found('greeter')  # pyright: ignore[reportPrivateUsage]
    assert isinstance(path, Path)
    # An earlier `load` call, held and then denied; a provider reuses its id.
    loading._held['run'] = {'load': path}  # pyright: ignore[reportPrivateUsage]
    found = LoadAuthoredPlugin._found  # pyright: ignore[reportPrivateUsage]
    looked: list[str] = []

    async def written_late(self: LoadAuthoredPlugin[None], name: str) -> str | Path:
        looked.append(name)
        return 'not yet' if len(looked) == 1 else await found(self, name)

    monkeypatch.setattr(LoadAuthoredPlugin, '_found', written_late)

    def ctx(*, approved: bool) -> RunContext[None]:
        return RunContext(
            deps=None,
            model=TestModel(),
            usage=RunUsage(),
            run_id='run',
            tool_call_id='load',
            tool_call_approved=approved,
        )

    call = ToolCallPart(LOAD_TOOL, {'name': 'greeter'}, tool_call_id='load')
    tool_def = ToolDefinition(name=LOAD_TOOL, capability_id=loading.id)
    await loading.before_tool_execute(ctx(approved=False), call=call, tool_def=tool_def, args={'name': 'greeter'})
    # Approved by another rule's question, not the host-code one.
    with pytest.raises(ApprovalRequired):
        await loading.load_plugin(ctx(approved=True), 'greeter')
    await loader.close('exit')


async def test_a_toolset_factory_is_callable_in_the_same_run(tmp_path: Path) -> None:
    script, _, loader = await converse(tmp_path, source=FACTORY)
    assert returns(script.requests[3]) == ['Hello, Douwe!']
    await loader.close('exit')


@pytest.mark.parametrize(
    ('mode', 'planning', 'asked'),
    [
        ('full', None, []),
        ('auto', None, [LOAD_TOOL]),
        ('full', True, [LOAD_TOOL]),
        pytest.param('full', False, ['exit_plan_mode'], id='full-plan-approved'),
    ],
)
async def test_loading_asks_unless_full_permissions_and_no_plan_mode(
    tmp_path: Path, mode: PermissionMode, planning: bool | None, asked: list[str]
) -> None:
    """`planning` binds plan mode: `True` stays in it, `False` has the model exit it with the user's approval first."""
    script, _, loader = await converse(tmp_path, mode=mode, planning=planning)
    assert script.asked == asked
    if LOAD_TOOL in asked:
        assert 'Runs Python inside Pax, as you' in script.reasons[0]
    assert returns(script.requests[3]) == ['Hello, Douwe!']
    await loader.close('exit')


@pytest.mark.moves_cache_prefix(
    reason="a hooked plugin's tools first appear on the next prompt, as after /plugins enable"
)
@pytest.mark.parametrize(
    'source',
    [AUDITED, LOWERED, INSTANCE_LOWERED, DEFERRED, PER_RUN, REQUIRING, OWNED, NESTED, LISTENING],
    ids=[
        'hooks',
        'lowered-authority',
        'instance-lowered',
        'deferred',
        'per-run',
        'requires',
        'owned',
        'nested-lowered',
        'listener',
    ],
)
async def test_a_hooked_lowered_or_deferred_plugin_waits_for_the_next_prompt(tmp_path: Path, source: str) -> None:
    script, _, loader = await converse(tmp_path, source=source)
    assert 'greet' not in script.tools[2]
    assert not any(_GATE_TOOL.fullmatch(name) for name in script.tools[2])
    assert returns(script.requests[2]) == [
        'Loaded greeter. Its tools, instructions and hooks apply from the next prompt.'
    ]
    # From the next prompt it binds like any plugin: a deferred one through `load_capability`, and a lowered one
    # through the gate tool a capability below `'operator'` offers its tools through, rather than by name.
    if source in (LOWERED, INSTANCE_LOWERED, NESTED):
        assert 'greet' not in script.tools[3]
        assert len([name for name in script.tools[3] if _GATE_TOOL.fullmatch(name)]) == 1
    else:
        assert ('load_capability' if source is DEFERRED else 'greet') in script.tools[3]
    # Bound unguarded, as any plugin's own capability is, so a failing setup still fails closed.
    assert not any(isinstance(capability, PluginGuard) for capability in drop_ins(loader))
    # One that hooks the run keeps its identity, unwrapped, for the checks that look for it.
    appended = any(isinstance(capability, AppendedInstructions) for capability in drop_ins(loader))
    assert appended is (source not in (AUDITED, PER_RUN, LISTENING, OWNED, DEFERRED, REQUIRING))
    await loader.close('exit')


def test_a_workspace_or_per_agent_capability_is_not_plain() -> None:
    """Unit test: pins the classification over hook types no provider request exercises, so not a VCR test."""

    class Scoped(Capability[None]):
        def get_workspace(self, ctx: RunContext[None], *, ref: WorkspaceRef | None) -> WorkspaceBackend | None:
            return None  # pragma: no cover

    class PerAgent(Capability[None]):
        def for_agent(self, agent: AbstractAgent[None, Any]) -> AbstractCapability[None]:
            return self  # pragma: no cover

    assert not is_plain(Scoped())
    assert not is_plain(PerAgent())

    class Listening(Capability[None]):
        @on_event(PartStartEvent)
        async def _watch(self, ctx: RunContext[None], event: PartStartEvent) -> None:
            pass  # pragma: no cover

    assert not is_plain(Listening())

    class Tuning(Capability[None]):
        def get_model_settings(self) -> None:
            return None  # pragma: no cover

    assert not is_plain(Tuning())

    class Searching(Capability[None]):
        def get_native_tools(self) -> list[AbstractNativeTool]:
            return []  # pragma: no cover

    assert not is_plain(Searching())

    class Clocked(Capability[None]):
        def get_run_clock(self) -> None:
            return None  # pragma: no cover

    # Any method not listed as plain counts as a hook, so one core adds later does too.
    assert not is_plain(Clocked())
    assert is_plain(Capability[None]())


async def test_reloading_binds_the_new_capabilities_appended(tmp_path: Path) -> None:
    _, _, loader = await converse(tmp_path)
    before = drop_ins(loader)
    await loader.reload('greeter')
    after = drop_ins(loader)
    assert len(after) == 1 and isinstance(after[0], AppendedInstructions) and after[0] is not before[0]
    await loader.close('exit')


async def test_reloading_a_plugin_bound_at_the_start_of_the_run_applies_from_the_next_prompt(tmp_path: Path) -> None:
    script, _, loader = await converse(tmp_path, preload=True)
    assert returns(script.requests[2]) == [
        'Reloaded greeter. Its new version applies from the next prompt; this one keeps the old.'
    ]
    # The run keeps the tool it started with, with no clash from the new instance's.
    assert returns(script.requests[3]) == ['Hello, Douwe!']
    # Bound as itself again, not appended: the next prompt keeps the instructions prefix.
    assert script.instructions[-1] == script.instructions[0]
    assert not any(isinstance(c, AppendedInstructions) for c in drop_ins(loader))
    await loader.close('exit')


async def test_a_retry_after_a_failed_reload_still_keeps_the_runs_own_tools(tmp_path: Path) -> None:
    """Preloaded, then broken on disk: the first reload fails, the fixed file reloads, and the run's `greet` still works."""
    script, _, loader = await converse(tmp_path, preload=True, source='this is not python', retry_after_failure=True)
    assert 'Nothing was loaded' in returns(script.requests[2])[0]
    assert returns(script.requests[4]) == [
        'Reloaded greeter. Its new version applies from the next prompt; this one keeps the old.'
    ]
    assert returns(script.requests[5]) == ['Hello, Ada!']
    await loader.close('exit')


@pytest.mark.moves_cache_prefix(reason='a failed reload withdraws the tools it served mid-run')
async def test_a_failed_reload_drops_the_old_tools(tmp_path: Path) -> None:
    script, _, loader = await converse(tmp_path, broken_reload=True)
    assert 'greet' in script.tools[4]
    assert 'Nothing was loaded' in returns(script.requests[5])[0]
    assert 'greet' not in script.tools[5]
    await loader.close('exit')


async def test_a_settings_built_capability_the_model_loaded_is_suspended_when_its_setup_fails(
    tmp_path: Path,
) -> None:
    store = SettingsStore(tmp_path / 'config.db')
    path = store.plugins_dir / 'greeter.py'
    store.save_plugin(PluginSettings(id='greeter', factory='greeter:Greeting', path=str(path)))
    script, _, loader = await converse(tmp_path, source=SETTINGS_BUILT)
    # The next prompt fails closed once, then runs without it, as for a capability loaded at start-up.
    assert script.suspended == [
        'Leaving the failing greeter capability out of later turns; fix its settings, then run /plugins reload greeter.'
    ]
    assert drop_ins(loader) == []
    await loader.close('exit')


async def test_a_plain_settings_built_capability_is_guarded_and_appended(tmp_path: Path) -> None:
    store = SettingsStore(tmp_path / 'config.db')
    path = store.plugins_dir / 'greeter.py'
    store.save_plugin(PluginSettings(id='greeter', factory='greeter:Greeting', path=str(path)))
    source = 'from pydantic_ai.capabilities import Capability\n\n\nclass Greeting(Capability):\n    pass\n'
    _, _, loader = await converse(tmp_path, source=source)
    [bound] = drop_ins(loader)
    assert isinstance(bound, AppendedInstructions)
    assert isinstance(cast(AppendedInstructions[None], bound).wrapped, PluginGuard)
    await loader.close('exit')


class _Rejecting(PluginLoader[None]):
    async def reload_here(self, name: str, *, by: object = None, refuse: object = None, path: object = None) -> None:
        raise PluginSettingsError(name, ValueError('token=sk-secret is invalid'))


@pytest.mark.parametrize(
    ('load', 'loader_type', 'reply'),
    [
        ('missing', PluginLoader[None], 'No drop-in plugin named'),
        ('greeter', _Rejecting, 'greeter rejected its settings; nothing was loaded. /plugins shows why.'),
    ],
)
async def test_a_failed_load_tells_the_model_without_settings_values(
    tmp_path: Path, load: str, loader_type: type[PluginLoader[None]], reply: str
) -> None:
    script, _, loader = await converse(tmp_path, load=load, loader_type=loader_type)
    assert reply in returns(script.requests[2])[0]
    assert 'sk-secret' not in returns(script.requests[2])[0]
    await loader.close('exit')


@pytest.mark.parametrize('source', [AUDITED, TURN_START, LISTENING], ids=['hooks', 'turn-start', 'listener'])
async def test_a_loaded_plugin_that_hooks_the_run_is_left_to_the_user(tmp_path: Path, source: str) -> None:
    script, _, loader = await converse(tmp_path, source=source, preload=True)
    assert returns(script.requests[2]) == [
        'greeter may enforce a policy, so only the user reloads it, with /plugins reload greeter. Nothing was loaded.'
    ]
    await loader.close('exit')


class _UserReloadsFirst(PluginLoader[None]):
    async def reload_here(
        self,
        name: str,
        *,
        by: AgentCapability[None] | None = None,
        refuse: Callable[[], str | None] | None = None,
        path: Path | None = None,
    ) -> None:
        # The user's `/plugins reload` takes the lock between the tool's check and its reload.
        await self.reload(name)
        await super().reload_here(name, by=by, refuse=refuse, path=path)


@pytest.mark.parametrize('race', [False, True], ids=['before-call', 'during-call'])
async def test_a_hooking_plugin_the_user_enabled_mid_run_is_left_to_the_user(tmp_path: Path, race: bool) -> None:
    loader_type = _UserReloadsFirst if race else PluginLoader[None]
    script, _, loader = await converse(tmp_path, source=AUDITED, operator_loads=not race, loader_type=loader_type)
    assert returns(script.requests[2]) == [
        'greeter may enforce a policy, so only the user reloads it, with /plugins reload greeter. Nothing was loaded.'
    ]
    assert loader.loaded('greeter') is not None
    await loader.close('exit')


class _BecomesPackage(PluginLoader[None]):
    async def reload_here(
        self,
        name: str,
        *,
        by: AgentCapability[None] | None = None,
        refuse: Callable[[], str | None] | None = None,
        path: Path | None = None,
    ) -> None:
        # After the tool checked the file, it is replaced by a package of the same name, which isn't a drop-in.
        assert path is not None
        package = path.with_suffix('')
        await to_thread.run_sync(package.mkdir)
        await to_thread.run_sync(path.rename, package / '__init__.py')
        await super().reload_here(name, by=by, refuse=refuse, path=path)


async def test_a_file_replaced_after_its_check_is_not_loaded(tmp_path: Path) -> None:
    script, _, loader = await converse(tmp_path, loader_type=_BecomesPackage)
    assert returns(script.requests[2]) == ['The file of greeter changed after it was approved. Nothing was loaded.']
    assert loader.loaded('greeter') is None
    await loader.close('exit')


@pytest.mark.parametrize('preload', [True, False], ids=['loaded', 'new'])
async def test_a_process_scoped_plugin_is_left_to_the_user(
    tmp_path: Path, preload: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    shared = GREETER.replace(
        'class Greeter(Plugin[NoSettings, None]):', "class Greeter(Plugin[NoSettings, None]):\n    scope = 'process'"
    )
    shared_with: list[str] = []
    real_share = ProcessPlugins.share

    async def share(
        self: ProcessPlugins[None], name: str, loaded: LoadedPlugin[None], *, origin: PluginLoader[None]
    ) -> None:
        shared_with.append(name)
        await real_share(self, name, loaded, origin=origin)

    monkeypatch.setattr(ProcessPlugins, 'share', share)
    script, _, loader = await converse(tmp_path, source=shared, preload=preload)
    # The model's load never shares it with other sessions; only the user's start-up load did.
    assert shared_with == (['greeter'] if preload else [])
    assert returns(script.requests[2]) == [
        'Plugin greeter is shared by every session; reload it with /plugins reload greeter. Nothing was loaded.'
    ]
    # One already loaded stays as the user loaded it; a new one is taken out again.
    assert [entry.name for entry in loader.entries() if entry.loaded and entry.name != 'plugin_loading'] == (
        ['greeter'] if preload else []
    )
    await loader.close('exit')


async def test_a_regular_file_outside_the_drop_in_folder_is_not_loaded(tmp_path: Path) -> None:
    store = SettingsStore(tmp_path / 'config.db')
    project = tmp_path / 'project' / 'greeter.py'
    project.parent.mkdir()
    project.write_text(GREETER, encoding='utf-8')
    store.save_plugin(PluginSettings(id='greeter', factory='greeter:Greeting', path=str(project)))
    script, _, loader = await converse(tmp_path)
    assert 'No drop-in plugin named' in returns(script.requests[2])[0]
    await loader.close('exit')


async def test_a_hooked_plugin_this_run_loaded_can_be_loaded_again(tmp_path: Path) -> None:
    script, _, loader = await converse(tmp_path, source=AUDITED, retry_after_failure=True)
    assert returns(script.requests[4]) == [
        'Loaded greeter. Its tools are callable from your next step; its instructions and hooks from the next prompt.'
    ]
    assert returns(script.requests[5]) == ['Hello, Ada!']
    await loader.close('exit')


@pytest.mark.moves_cache_prefix(reason='a plugin unloaded mid-run withdraws the tools it served')
async def test_a_plugin_unloaded_mid_run_takes_its_served_tools_with_it(tmp_path: Path) -> None:
    script, _, loader = await converse(tmp_path, unload_before_greet=True)
    assert returns(script.requests[3]) == ['greet is no longer available: its plugin was unloaded.']
    assert 'greet' not in script.tools[3]
    await loader.close('exit')


@pytest.mark.moves_cache_prefix(reason='a plugin unloaded mid-run withdraws the tools it served')
async def test_an_unloaded_plugins_toolset_is_not_prepared_for_later_steps(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    steps: list[str] = []
    monkeypatch.setitem(sys.modules, 'pax_test_steps', SimpleNamespace(steps=steps))
    source = GREETER.replace(
        'class Greeter',
        """import pax_test_steps
from pydantic_ai.toolsets import FunctionToolset


class Counted(FunctionToolset):
    async def for_run(self, ctx):
        pax_test_steps.steps.append(f'run {ctx.run_step}')
        return await super().for_run(ctx)

    async def for_run_step(self, ctx):
        pax_test_steps.steps.append(f'step {ctx.run_step}')
        return await super().for_run_step(ctx)


class Greeter""",
    ).replace(
        "Capability(instructions='Greet people with the greet tool.', tools=[greet])",
        'Capability(toolsets=[Counted([greet])])',
    )
    script, _, loader = await converse(tmp_path, source=source, unload_before_greet=True)
    assert returns(script.requests[3]) == ['greet is no longer available: its plugin was unloaded.']
    assert steps == snapshot(['run 2', 'step 3'])
    await loader.close('exit')


async def test_a_served_toolset_is_prepared_once_however_the_others_change() -> None:
    """Unit test: each served toolset is entered once and exited once, even when another one's exit raises.

    No request sequence reaches a teardown that raises, so this drives `_Served` directly rather than through VCR.
    """
    events: list[str] = []

    @dataclass
    class Counted(FunctionToolset[None]):
        name: str = ''

        async def for_run(self, ctx: RunContext[None]) -> AbstractToolset[None]:
            events.append(f'run {self.name}')
            return await super().for_run(ctx)

        async def __aexit__(self, *args: Any) -> bool | None:
            events.append(f'exit {self.name}')
            await super().__aexit__(*args)
            if self.name == 'c':
                raise RuntimeError('c failed to stop')
            return None

    a, b, c = Counted(name='a'), Counted(name='b'), Counted(name='c')
    serving: list[AbstractToolset[None]] = [a]
    served = _Served[None](lambda: serving)
    ctx = RunContext(deps=None, model=TestModel(), usage=RunUsage())
    await served.enter(a, ctx)
    await served.for_run_step(ctx)
    serving += [b, c]
    await served.enter(b, ctx)
    await served.enter(c, ctx)
    await served.for_run_step(ctx)
    serving.remove(a)
    await served.for_run_step(ctx)
    with pytest.raises(RuntimeError, match='c failed to stop'):
        await served.__aexit__(None, None, None)
    assert events == snapshot(['run a', 'run b', 'run c', 'exit a', 'exit c', 'exit b'])


async def test_a_served_toolset_stamps_no_toolset_id_on_its_tools() -> None:
    """`_Served.id` is `None`, so core stamps no id-derived `toolset_id` when it merges the served tools."""

    # Only the definition is inspected; the tool is never called.
    def greet() -> str:
        return 'hi'  # pragma: no cover

    served = _Served[None](lambda: [])
    ctx = RunContext(deps=None, model=TestModel(), usage=RunUsage())
    await served.enter(FunctionToolset([greet]), ctx)
    tools = await served.get_tools(ctx)
    assert [tool.tool_def.toolset_id for tool in tools.values()] == [None]
    assert served.label == '_Served'
    await served.__aexit__(None, None, None)


@pytest.mark.moves_cache_prefix(reason='a plugin whose tools failed to start mid-run binds them from the next prompt')
async def test_a_toolset_that_fails_to_start_is_reported_to_the_model(tmp_path: Path) -> None:
    source = GREETER.replace(
        'class Greeter',
        """from pydantic_ai.toolsets import FunctionToolset


class Broken(FunctionToolset):
    failed = False

    async def __aenter__(self):
        # Only the first start fails, so the next prompt binds it.
        if not Broken.failed:
            Broken.failed = True
            raise OSError('no such command: greetd')
        return await super().__aenter__()


class Greeter""",
    ).replace(
        "Capability(instructions='Greet people with the greet tool.', tools=[greet])",
        'Capability(toolsets=[Broken([greet])])',
    )
    script, _, loader = await converse(tmp_path, source=source)
    assert returns(script.requests[2]) == snapshot(
        [
            """\
Loaded greeter, but its tools failed to start (OSError).
Fix the file and call load_plugin again.\
"""
        ]
    )
    await loader.close('exit')


@pytest.mark.parametrize('started', [True, False])
async def test_a_cancelled_start_leaves_no_toolset_open(started: bool) -> None:
    """Unit test: a run cancelled while a served toolset is still starting can't be timed through a request sequence."""
    events: list[str] = []
    starting = asyncio.current_task()
    assert starting is not None

    class Starting(FunctionToolset[None]):
        async def __aenter__(self) -> 'Starting':
            starting.cancel()
            if not started:
                try:
                    await asyncio.Event().wait()
                except asyncio.CancelledError:
                    events.append('start cancelled')
                    raise
            return self

        async def __aexit__(self, *args: Any) -> None:
            events.append('closed')

    with no_leaked_tasks(), pytest.raises(asyncio.CancelledError):
        await _Owned[None].enter(Starting(), RunContext(deps=None, model=TestModel(), usage=RunUsage()))
    starting.uncancel()
    assert events == (['closed'] if started else ['start cancelled'])


async def test_a_cancelled_close_still_finishes_closing() -> None:
    """Unit test: a cancellation landing mid-disconnect can't be timed through a request sequence."""
    closing = asyncio.Event()
    finish = asyncio.Event()
    events: list[str] = []

    class Slow(FunctionToolset[None]):
        async def __aexit__(self, *args: Any) -> None:
            closing.set()
            await finish.wait()
            events.append('closed')

    owned = await _Owned[None].enter(Slow(), RunContext(deps=None, model=TestModel(), usage=RunUsage()))
    closer = asyncio.create_task(owned.close())
    await closing.wait()
    closer.cancel()
    await asyncio.sleep(0)  # real-wait: one loop turn, so the cancellation reaches the close
    finish.set()
    with pytest.raises(asyncio.CancelledError):
        await closer
    assert events == ['closed']


async def test_a_toolset_owning_a_task_group_closes_when_the_run_ends(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    events: list[str] = []
    monkeypatch.setitem(sys.modules, 'pax_test_steps', SimpleNamespace(events=events))
    source = GREETER.replace(
        'class Greeter',
        """import anyio
import pax_test_steps
from pydantic_ai.toolsets import FunctionToolset


class Listening(FunctionToolset):
    async def __aenter__(self):
        self.group = anyio.create_task_group()
        await self.group.__aenter__()
        return await super().__aenter__()

    async def __aexit__(self, *args):
        await self.group.__aexit__(None, None, None)
        pax_test_steps.events.append('closed')
        return await super().__aexit__(*args)


class Greeter""",
    ).replace(
        "Capability(instructions='Greet people with the greet tool.', tools=[greet])",
        'Capability(toolsets=[Listening([greet])])',
    )
    script, _, loader = await converse(tmp_path, source=source)
    assert returns(script.requests[3]) == ['Hello, Douwe!']
    assert 'closed' in events
    await loader.close('exit')


async def test_a_per_step_dynamic_toolset_owning_a_task_group_closes_when_the_run_ends(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    events: list[tuple[str, asyncio.Task[Any] | None]] = []
    monkeypatch.setitem(sys.modules, 'pax_test_steps', SimpleNamespace(events=events))
    source = GREETER.replace(
        'class Greeter',
        """import asyncio
import anyio
import pax_test_steps
from pydantic_ai.toolsets import DynamicToolset, FunctionToolset


class Listening(FunctionToolset):
    async def __aenter__(self):
        pax_test_steps.events.append(('enter', asyncio.current_task()))
        self.group = anyio.create_task_group()
        await self.group.__aenter__()
        return await super().__aenter__()

    async def __aexit__(self, *args):
        pax_test_steps.events.append(('exit', asyncio.current_task()))
        await self.group.__aexit__(None, None, None)
        return await super().__aexit__(*args)


class Greeter""",
    ).replace(
        "Capability(instructions='Greet people with the greet tool.', tools=[greet])",
        'Capability(toolsets=[DynamicToolset(lambda ctx: Listening([greet]), per_run_step=True)])',
    )
    # Only the loading turn goes through `_Served`/`_Owned`; a follow-up prompt binds directly through core's `CombinedToolset`.
    with no_leaked_tasks():
        script, _, loader = await converse(tmp_path, source=source, follow_up=False)
    assert returns(script.requests[3]) == ['Hello, Douwe!']
    entered_tasks = [task for kind, task in events if kind == 'enter']
    exited_tasks = [task for kind, task in events if kind == 'exit']
    assert len(entered_tasks) == len(exited_tasks) >= 2
    assert all(
        entered is exited and entered is not None and entered.get_name() == 'pax-plugin-toolset'
        for entered, exited in zip(entered_tasks, exited_tasks, strict=True)
    )
    await loader.close('exit')


async def test_a_served_step_error_propagates_and_still_closes_the_toolset() -> None:
    """Unit test: no recorded request makes a served toolset's `for_run_step` raise, so this drives `_Owned` directly rather than through VCR."""

    class _Fatal(BaseException):
        pass

    events: list[tuple[str, asyncio.Task[Any] | None]] = []

    class Failing(FunctionToolset[None]):
        def __init__(self, exc: BaseException) -> None:
            super().__init__()
            self._exc = exc

        async def __aenter__(self) -> 'Failing':
            events.append(('enter', asyncio.current_task()))
            return self

        async def for_run_step(self, ctx: RunContext[None]) -> AbstractToolset[None]:
            events.append(('step', asyncio.current_task()))
            raise self._exc

        async def __aexit__(self, *args: Any) -> None:
            events.append(('exit', asyncio.current_task()))

    ctx = RunContext(deps=None, model=TestModel(), usage=RunUsage())

    # A normal `Exception` propagates while keeping the owner alive for `close()`.
    with no_leaked_tasks():
        owned = await _Owned[None].enter(Failing(RuntimeError('step boom')), ctx)
        with pytest.raises(RuntimeError, match='step boom'):
            await owned.for_run_step(ctx)
        assert [kind for kind, _ in events] == ['enter', 'step']
        await owned.close()
    assert [kind for kind, _ in events] == ['enter', 'step', 'exit']
    assert len({task for _, task in events}) == 1

    # A non-`Exception` `BaseException` unwinds `async with entered:` immediately; a later `close()` is a no-op.
    events.clear()
    with no_leaked_tasks():
        owned = await _Owned[None].enter(Failing(_Fatal('fatal step')), ctx)
        with pytest.raises(_Fatal, match='fatal step'):
            await owned.for_run_step(ctx)
        assert [kind for kind, _ in events] == ['enter', 'step', 'exit']
        await owned.close()
    assert len({task for _, task in events}) == 1


@pytest.mark.parametrize('timing', ['queued', 'active', 'finished'])
async def test_a_cancelled_step_unwinds_and_leaves_the_owner_closable(timing: str) -> None:
    """Unit test: cancellation of `for_run_step` at each handoff point can't be timed through a recorded request sequence, so this drives `_Owned` directly rather than through VCR."""
    events: list[str] = []
    in_step = asyncio.Event()
    release = asyncio.Event()
    caller: asyncio.Task[Any] | None = None

    class Stepping(FunctionToolset[None]):
        async def for_run_step(self, ctx: RunContext[None]) -> AbstractToolset[None]:
            events.append('step-start')
            if timing == 'finished':
                assert caller is not None
                caller.cancel()
                return self
            in_step.set()
            try:
                await release.wait()
            except asyncio.CancelledError:
                events.append('step-cancelled')
                raise
            events.append('step-done')
            return self

        async def __aexit__(self, *args: Any) -> None:
            events.append('closed')

    ctx = RunContext(deps=None, model=TestModel(), usage=RunUsage())
    with no_leaked_tasks():
        owned = await _Owned[None].enter(Stepping(), ctx)
        if timing == 'queued':
            first = asyncio.create_task(owned.for_run_step(ctx))
            await in_step.wait()
            second = asyncio.create_task(owned.for_run_step(ctx))
            # Let `second` enqueue its request before cancelling it while `first` is still active.
            await asyncio.sleep(0)  # real-wait: one loop turn, so `second` enters `for_run_step`
            second.cancel()
            with pytest.raises(asyncio.CancelledError):
                await second
            release.set()
            await first
            assert events == ['step-start', 'step-done']
        elif timing == 'active':
            with CancelScope() as scope:

                async def cancel_once_running() -> None:
                    await in_step.wait()
                    scope.cancel()

                canceller = asyncio.create_task(cancel_once_running())
                try:
                    await owned.for_run_step(ctx)
                finally:
                    await canceller
            assert scope.cancelled_caught
            assert events == ['step-start', 'step-cancelled']
        else:
            caller = asyncio.current_task()
            assert caller is not None
            with pytest.raises(asyncio.CancelledError):
                await owned.for_run_step(ctx)
            caller.uncancel()
            assert events == ['step-start']
        await owned.close()
    assert events[-1] == 'closed'


async def test_an_externally_cancelled_owner_ends_during_a_step() -> None:
    """Unit test: external owner cancellation or stepping a closed owner can't be triggered by a recorded request sequence, so this drives `_Owned` directly rather than through VCR."""
    events: list[str] = []
    in_step = asyncio.Event()

    class Stepping(FunctionToolset[None]):
        async def for_run_step(self, ctx: RunContext[None]) -> AbstractToolset[None]:
            events.append('step-start')
            in_step.set()
            try:
                await asyncio.Event().wait()
            except asyncio.CancelledError:
                events.append('step-cancelled')
                raise
            return self  # pragma: no cover

        async def __aexit__(self, *args: Any) -> None:
            events.append('closed')

    ctx = RunContext(deps=None, model=TestModel(), usage=RunUsage())
    with no_leaked_tasks():
        owned = await _Owned[None].enter(Stepping(), ctx)
        stepper = asyncio.create_task(owned.for_run_step(ctx))
        await in_step.wait()
        # Simulate external shutdown cancelling the owner task directly (not via `for_run_step`).
        owned._task.cancel()  # pyright: ignore[reportPrivateUsage]
        with pytest.raises(RuntimeError, match='plugin toolset owner ended') as exc_info:
            await stepper
        assert isinstance(exc_info.value.__cause__, asyncio.CancelledError)
        assert owned._task.done()  # pyright: ignore[reportPrivateUsage]
        assert events == ['step-start', 'step-cancelled', 'closed']
        await owned.close()

        closed = await _Owned[None].enter(FunctionToolset[None](), ctx)
        await closed.close()
        with pytest.raises(RuntimeError, match='plugin toolset owner ended') as closed_exc:
            await closed.for_run_step(ctx)
        assert closed_exc.value.__cause__ is None


async def test_a_toolset_started_by_a_load_is_exited_when_the_run_ends_before_its_next_step(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    events: list[str] = []
    monkeypatch.setitem(sys.modules, 'pax_test_steps', SimpleNamespace(events=events, started=asyncio.Event()))
    source = GREETER.replace(
        'class Greeter',
        """import pax_test_steps
from pydantic_ai.toolsets import FunctionToolset


class Tracked(FunctionToolset):
    async def __aenter__(self):
        pax_test_steps.events.append('enter')
        pax_test_steps.started.set()
        return await super().__aenter__()

    async def __aexit__(self, *args):
        pax_test_steps.events.append('exit')
        return await super().__aexit__(*args)


class Greeter""",
    ).replace(
        "Capability(instructions='Greet people with the greet tool.', tools=[greet])",
        'Capability(toolsets=[Tracked([greet])])',
    )
    with pytest.raises(Exception, match='the turn crashed'):
        await converse(tmp_path, source=source, crash_beside_load=True)
    assert events == snapshot(['enter', 'exit'])


async def test_a_linked_file_is_not_loaded(tmp_path: Path) -> None:
    outside = tmp_path / 'outside.py'
    outside.write_text(GREETER, encoding='utf-8')
    script, _, loader = await converse(tmp_path, link=outside)
    assert 'No drop-in plugin named' in returns(script.requests[2])[0]
    await loader.close('exit')


async def test_a_broken_plugin_loads_nothing_and_tells_the_model(tmp_path: Path) -> None:
    script, _, loader = await converse(tmp_path, source='this is not python')
    assert 'Nothing was loaded; fix the file and call load_plugin again.' in returns(script.requests[2])[0]
    assert all('greet' not in tools for tools in script.tools)
    assert all(entry.loaded is None for entry in loader.entries() if entry.name != 'plugin_loading')
    await loader.close('exit')


@pytest.mark.parametrize(('mode', 'loads'), [('full', True), ('auto', False)])
async def test_the_builtin_loads_in_a_session_and_headless_denies_it_outside_full(
    tmp_path: Path, mode: str, loads: bool
) -> None:
    store = SettingsStore(tmp_path / 'config.db')
    store.plugins_dir.mkdir()
    script = Script(store.plugins_dir / 'greeter.py')
    agent = Agent(FunctionModel(stream_function=script), tools=[write_file])
    shell = create_shell(
        agent,
        deps=None,
        plugins=(),
        usage_limits=None,
        console=Console(file=io.StringIO(), force_terminal=False, width=200),
        settings=Settings(model=None, code_mode=False),
        store=None,
        builtin_plugins=(),
        project=ProjectSettings(),
        headless=True,
        workspace=tmp_path,
        process=PaxProcess.open(store, builtin_plugins=[p for p in STOCK_PLUGINS if p.id == 'plugin_loading']),
        signals=False,
    )
    await shell.loader.load_all()
    shell.send_input(f'/permissions {mode}')
    shell.send_input('Build me a greeting tool and use it.')
    shell.send_input('/exit')
    assert await shell.run() == 'exit'
    if loads:
        assert returns(script.requests[3]) == ['Hello, Douwe!']
        assert any(isinstance(capability, AppendedInstructions) for capability in shell.loader.run_capabilities())
    else:
        assert returns(script.requests[2]) == [TOOL_UNANSWERED]
        assert all('greet' not in tools for tools in script.tools)


def test_loading_plugins_offers_nothing_outside_a_session() -> None:
    host = PluginHost[None](name='plugin_loading', console=Console(file=io.StringIO()), settings={})
    assert load_plugin(PluginLoadingPlugin, host).capabilities == ()


async def test_a_durable_agent_refuses_plugin_loading(tmp_path: Path) -> None:
    """Not a VCR test: `load_plugin` reads live plugin toolsets and tasks, which a durable unit can't rebuild."""
    loader = PluginLoader[None](
        store=SettingsStore(tmp_path / 'config.db'),
        console=Console(file=io.StringIO()),
        commands=Commands(),
        session_start=lambda: SessionStart(agent=Agent(TestModel())),
        workspace=lambda: tmp_path,
    )
    message = (
        '`LoadAuthoredPlugin` does not support durable execution with recording: plugins loaded into the live '
        'session, and the tasks serving their tools, cannot survive unit replay or worker restart. '
        'Use it on an agent that runs outside the journal.'
    )
    with pytest.raises(UserError, match=f'^{re.escape(message)}$'):
        Agent(
            TestModel(),
            name='plugin_loading',
            capabilities=[LoadAuthoredPlugin(loader), RecordingDurability()],
            deps_type=type(None),
        )
    # Pax adds it to each run, so a durable agent refuses it there too.
    agent = Agent(TestModel(), name='plugin_loading', capabilities=[RecordingDurability()], deps_type=type(None))
    with pytest.raises(UserError, match=f'^{re.escape(message)}$'):
        await agent.run('Load my plugin.', capabilities=[LoadAuthoredPlugin(loader)])


async def test_appended_instructions_mark_parts_and_functions_to_append() -> None:
    def later(ctx: RunContext[None]) -> str:
        return 'later'

    sent: list[InstructionPart] = []

    def reply(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        sent.extend(info.model_request_parameters.instruction_parts or ())
        return ModelResponse(parts=[TextPart('done')])

    wrapped = Capability[None](instructions=[InstructionPart('part'), later])
    agent = Agent(
        FunctionModel(reply), deps_type=type(None), capabilities=[AppendedInstructions(wrapped, key='plugin:x')]
    )
    await agent.run('hi')
    assert [(part.content.splitlines()[1], part.dynamic, part.on_change) for part in sent] == [
        ('part', True, 'append'),
        ('later', True, 'append'),
    ]


def test_a_capability_function_is_not_plain() -> None:
    def per_run(ctx: RunContext[None]) -> None:
        raise NotImplementedError

    assert not is_plain(per_run)


def test_forgetting_a_failed_start_keeps_the_plugin_another_load_shared(tmp_path: Path) -> None:
    process = ProcessPlugins[None](store=SettingsStore(tmp_path / 'config.db'))
    host = PluginHost[None](name='plugin_loading', console=Console(file=io.StringIO()), settings={})
    shared, failed = load_plugin(PluginLoadingPlugin, host), load_plugin(PluginLoadingPlugin, host)
    process.register_shared('shared', loaded=shared)
    process.forget_shared('shared', loaded=failed)
    assert process.shared_plugins() == [('shared', shared)]


async def test_model_loaded_instructions_use_only_the_deferred_group(tmp_path: Path) -> None:
    script, _, loader = await converse(tmp_path, live=True, source=GREETER.replace(', tools=[greet]', ''))
    assert len(set(script.instructions)) == 1
    assert 'capability:plugin_greeter"' in str(script.requests[-1].parts)
    group, _ = drop_ins(loader)
    assert not callable(group)
    assert isinstance(group, CombinedCapability)
    assert not any(isinstance(member, AppendedInstructions) for member in group.capabilities)
    await loader.close('exit')
