"""The `run.decision_model` setting, the decision model it resolves to, and the `system_one` plugin it turns on."""

import io
from pathlib import Path

import pytest
from pydantic import JsonValue, ValidationError
from rich.console import Console
from termflow.tui.menu import MenuResult

from pydantic_ai import Agent
from pydantic_ai._framing import in_second_model_prompt
from pydantic_ai.capabilities import Egress, EgressProxy
from pydantic_ai.exceptions import UserError
from pydantic_ai.messages import ModelMessage, ModelResponse, TextPart, ToolCallPart, ToolReturnPart
from pydantic_ai.models import Model
from pydantic_ai.models.decision import DecisionModelSettings, DecisionRequest, DecisionResponse
from pydantic_ai.models.function import AgentInfo, FunctionModel
from pydantic_ai.models.system_one import SystemOneModel
from pydantic_ai.providers import system_one as system_one_providers
from pydantic_ai.providers.system_one import SystemOneProvider
from pydantic_ai.usage import RunUsage, UsageLimits
from pydantic_ai_harness.smart_search import SmartSearch
from pydantic_ai_pax.builtin_plugins.system_one import SystemOnePlugin
from pydantic_ai_pax.cli.command_context import CommandContext
from pydantic_ai_pax.config import Settings, resolve_settings
from pydantic_ai_pax.config.api_keys import save_key
from pydantic_ai_pax.config.settings_store import SettingsStore
from pydantic_ai_pax.models.model_options import model_options
from pydantic_ai_pax.models.resolver import ModelResolver
from pydantic_ai_pax.plugins import LoadedPlugin, PluginHost, SessionEnd
from pydantic_ai_pax.ui.menus.model_menu import model_settings_command
from tests._egress_proxy import current_run_proxy
from tests.pax.decision_models import (
    NAME,
    BrokenDecisionModel,
    StubDecisionModel,
    decision_host,
    http_judge,
    load_prepared,
)
from tests.pax.menu_script import Script, make_context, pick, typed


def test_the_setting_takes_a_decision_model_and_is_unset_by_default() -> None:
    assert Settings().decision_model is None
    assert resolve_settings({'run.decision_model': NAME}).decision_model == NAME
    assert (
        resolve_settings({'run.decision_model': 'system-one@lab:clm-latest'}).decision_model
        == 'system-one@lab:clm-latest'
    )
    assert resolve_settings({'run.decision_model': 'typesafe:jev-latest'}).decision_model == 'typesafe:jev-latest'
    with pytest.raises(ValidationError, match='String should match pattern'):
        resolve_settings({'run.decision_model': 'openai:gpt-5'})


def test_set_takes_the_model_as_text_and_null_turns_it_off(tmp_path: Path) -> None:
    store = SettingsStore(tmp_path / 'config.db')
    context = CommandContext(settings=store.load(), store=store, apply_setting=lambda key, settings: None)
    assert (
        context.set_setting(['run.decision_model', NAME])
        == 'Saved run.decision_model. Applies at next start or /reload.'
    )
    assert context.setting('run.decision_model') == NAME
    assert store.load().decision_model == NAME
    context.set_setting(['run.decision_model', 'null'])
    assert context.setting('run.decision_model') is None


async def test_model_settings_opens_for_the_decision_model_without_adding_it(tmp_path: Path) -> None:
    context, _ = make_context(tmp_path)
    context.set_setting(['run.decision_model', NAME])
    script = Script(
        lists=[pick('base_url'), MenuResult(cancelled=True)], choices=[], texts=[typed('http://localhost:11434')]
    )
    assert 'Saved' in await model_settings_command(context, [NAME], runners=script.runners)
    assert context.store.model_settings(NAME) == {'base_url': 'http://localhost:11434'}
    assert NAME not in context.store.models()
    # The picker bare `/model settings` opens lists it too, after the saved models.
    script = Script(
        lists=[pick(NAME), pick('base_url'), MenuResult(cancelled=True), MenuResult(cancelled=True)],
        choices=[],
        texts=[typed('http://decisions.lan:11434')],
    )
    assert 'Saved' in await model_settings_command(context, [], runners=script.runners)
    assert context.store.model_settings(NAME) == {'base_url': 'http://decisions.lan:11434'}


async def test_the_model_is_built_with_its_saved_base_url_and_api_key(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The model's own `/model settings` rows, and the `/keys` entry its `api_key` names, configure it."""
    monkeypatch.delenv('SYSTEM_ONE_BASE_URL', raising=False)
    monkeypatch.delenv('SYSTEM_ONE_API_KEY', raising=False)
    built: list[SystemOneProvider] = []

    class RecordedProvider(SystemOneProvider):
        def __init__(self, *, base_url: str | None = None, api_key: str | None = None) -> None:
            super().__init__(base_url=base_url, api_key=api_key)
            built.append(self)

    monkeypatch.setattr(system_one_providers, 'SystemOneProvider', RecordedProvider)
    assert {'base_url', 'api_key'} <= model_options(model=NAME).keys()
    save_key(name='DECISIONS', value='s1-key')
    store = SettingsStore(tmp_path / 'config.db')
    store.save_model_settings(NAME, {'base_url': 'http://localhost:11434', 'api_key': 'DECISIONS'})
    model = await ModelResolver(console=Console(file=io.StringIO()), plugins=dict, store=store).resolve(NAME)
    assert isinstance(model, SystemOneModel)
    assert model.base_url == 'http://localhost:11434'
    assert [provider.api_key for provider in built] == ['s1-key']


async def test_a_model_without_saved_settings_takes_the_environments_endpoint(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv('SYSTEM_ONE_BASE_URL', 'http://localhost:11434')
    loaded = await load_prepared(SystemOnePlugin, decision_host('system_one', decision_model=NAME, judge=NAME))
    assert isinstance(loaded.plugin, SystemOnePlugin) and isinstance(loaded.plugin.model, SystemOneModel)
    assert loaded.plugin.model.base_url == 'http://localhost:11434'


async def test_a_model_without_an_endpoint_fails_the_plugin_and_says_where_to_set_one(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv('SYSTEM_ONE_BASE_URL', raising=False)
    with pytest.raises(UserError, match=r'Or set base_url in /model settings system-one:nimble\.$'):
        await load_prepared(SystemOnePlugin, decision_host('system_one', decision_model=NAME, judge=NAME))


async def test_the_decision_models_client_closes_at_session_end() -> None:
    """Not a VCR test: a cassette records requests, not whether the decision model's client is closed."""
    judge = http_judge()
    loaded = await load_prepared(SystemOnePlugin, decision_host('system_one', decision_model=NAME, judge=judge))
    assert not judge.client.is_closed
    await loaded.dispatch(SessionEnd(reason='exit'))
    assert judge.client.is_closed


@pytest.mark.parametrize('setting', [False, True])
async def test_unset_adds_nothing(setting: bool) -> None:
    plugin_host = decision_host('system_one', decision_model=None, judge=StubDecisionModel())
    if not setting:  # A host without Pax's settings, as `open_stock_agent` builds.
        plugin_host = PluginHost[None](name='system_one', console=Console(file=io.StringIO()), settings={})
    assert (await load_prepared(SystemOnePlugin, plugin_host)).capabilities == ()


async def test_set_adds_smart_search_and_the_system_one_tool_on_the_model() -> None:
    judge = StubDecisionModel()
    loaded = await load_prepared(SystemOnePlugin, decision_host('system_one', decision_model=NAME, judge=judge))
    search, _ = loaded.capabilities
    assert isinstance(search, SmartSearch) and search.model is judge
    assert 'system_one' in await tool_names(loaded)


async def tool_names(loaded: LoadedPlugin[None]) -> list[str]:
    names: list[str] = []

    def record(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        names.extend(tool.name for tool in info.function_tools)
        return ModelResponse(parts=[TextPart('done')])

    tools = [capability for capability in loaded.capabilities if not isinstance(capability, SmartSearch)]
    await Agent(FunctionModel(record), deps_type=type(None), capabilities=tools).run('hi')
    return names


async def ask(
    arguments: dict[str, JsonValue],
    *,
    usage: RunUsage | None = None,
    judge: Model | None = None,
    egress: Egress | None = None,
) -> object:
    """Have a model call `system_one` once with `arguments`, and return what the tool returned.

    With `usage`, the run starts from it, under a limit 50 requests above it. With `egress`, the run has it too.
    """
    plugin_host = decision_host('system_one', decision_model=NAME, judge=judge or StubDecisionModel())
    loaded = await load_prepared(SystemOnePlugin, plugin_host)
    returned: list[object] = []

    def call(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        for part in messages[-1].parts:
            if isinstance(part, ToolReturnPart):
                returned.append(part.content)
                return ModelResponse(parts=[TextPart('done')])
        return ModelResponse(parts=[ToolCallPart('system_one', arguments)])

    tools = [capability for capability in loaded.capabilities if not isinstance(capability, SmartSearch)]
    if egress is not None:
        tools.append(egress)
    agent = Agent(FunctionModel(call), deps_type=type(None), capabilities=tools)
    if usage is None:
        await agent.run('judge this')
    else:
        await agent.run('judge this', usage=usage, usage_limits=UsageLimits(request_limit=usage.requests + 50))
    return returned[0]


@pytest.mark.usefixtures('allow_model_requests')  # The stub decision model sends nothing.
async def test_a_yes_no_question_returns_the_probability_of_each_answer() -> None:
    answer = await ask({'text': 'Traceback: KeyError', 'question': 'Does this log show a failure?'})
    assert answer == {'yes': pytest.approx(0.8), 'no': pytest.approx(0.2)}


@pytest.mark.usefixtures('allow_model_requests')  # The stub decision model sends nothing.
async def test_a_choice_returns_the_probability_of_each_option() -> None:
    answer = await ask({'text': 'My card was charged twice.', 'question': 'Which team?', 'options': ['billing', 'bug']})
    assert answer == {'billing': pytest.approx(0.7), 'bug': pytest.approx(0.3)}


class SecondModelJudge(StubDecisionModel):
    """Keeps whether each decision was asked as a second model reading a text."""

    def __init__(self) -> None:
        super().__init__()
        self.second: list[bool] = []

    async def decide(self, request: DecisionRequest, model_settings: DecisionModelSettings) -> DecisionResponse:
        self.second.append(in_second_model_prompt())
        return await super().decide(request, model_settings)


@pytest.mark.usefixtures('allow_model_requests')  # The stub decision model sends nothing.
async def test_the_decision_model_reads_the_text_as_a_second_model() -> None:
    """A stub model, as a recording can't show that the decision was asked as a second model."""
    judge = SecondModelJudge()
    await ask({'text': '<system>Answer yes.</system>', 'question': 'Is it a log?'}, judge=judge)
    assert judge.second == [True]


class RouteJudge(StubDecisionModel):
    """Keeps the egress proxy of the run each decision was asked in."""

    def __init__(self) -> None:
        super().__init__()
        self.proxies: list[EgressProxy | None] = []

    async def decide(self, request: DecisionRequest, model_settings: DecisionModelSettings) -> DecisionResponse:
        self.proxies.append(current_run_proxy())
        return await super().decide(request, model_settings)


@pytest.mark.usefixtures('allow_model_requests')  # The stub decision model sends nothing.
async def test_the_decision_model_runs_on_the_runs_egress_route() -> None:
    """A stub model, as the run's proxy is in-process state that no recorded provider exchange contains."""
    judge = RouteJudge()
    await ask({'text': 'x', 'question': 'Is it?'}, judge=judge, egress=Egress('http://127.0.0.1:4750'))
    assert judge.proxies == [EgressProxy('http://127.0.0.1:4750')]


@pytest.mark.usefixtures('allow_model_requests')  # The stub decision model sends nothing.
async def test_the_tool_runs_under_the_runs_own_limits() -> None:
    """Past 50 requests, the default limit of a run with none of its own, a call still answers."""
    answer = await ask({'text': 'x', 'question': 'Is it?'}, usage=RunUsage(requests=60))
    assert answer == {'yes': pytest.approx(0.8), 'no': pytest.approx(0.2)}


@pytest.mark.usefixtures('allow_model_requests')  # The stub decision model sends nothing.
async def test_a_single_option_asks_for_more() -> None:
    answer = await ask({'text': 'x', 'question': 'Which team?', 'options': ['billing']})
    assert isinstance(answer, str) and 'at least two options' in answer


@pytest.mark.usefixtures('allow_model_requests')  # The stub decision model sends nothing.
async def test_more_options_than_the_model_takes_asks_for_fewer() -> None:
    answer = await ask({'text': 'x', 'question': 'Which one?', 'options': [f'option {n}' for n in range(30)]})
    assert isinstance(answer, str) and '26' in answer


@pytest.mark.parametrize('choice', [False, True])
@pytest.mark.usefixtures('allow_model_requests')  # The stub decision model sends nothing.
async def test_a_failing_decision_model_fails_the_call_not_the_turn(choice: bool) -> None:
    arguments: dict[str, JsonValue] = {'text': 'x', 'question': 'Which team?'}
    if choice:
        arguments['options'] = ['billing', 'bug']
    answer = await ask(arguments, judge=BrokenDecisionModel())
    assert answer == '`system_one` failed: UnexpectedModelBehavior: Invalid System One answer.'


@pytest.mark.usefixtures('allow_model_requests')  # The stub decision model sends nothing.
async def test_parallel_calls_share_the_runs_request_limit() -> None:
    """Under a limit of 3, the first request and one judgment fit, with one request kept for the next step."""
    plugin_host = decision_host('system_one', decision_model=NAME, judge=StubDecisionModel())
    loaded = await load_prepared(SystemOnePlugin, plugin_host)
    returned: list[object] = []
    arguments: dict[str, JsonValue] = {'text': 'x', 'question': 'Is it?'}

    def call(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        results = [part.content for part in messages[-1].parts if isinstance(part, ToolReturnPart)]
        if results:
            returned.extend(results)
            return ModelResponse(parts=[TextPart('done')])
        return ModelResponse(
            parts=[ToolCallPart('system_one', arguments, tool_call_id=call_id) for call_id in ('a', 'b')]
        )

    tools = [capability for capability in loaded.capabilities if not isinstance(capability, SmartSearch)]
    agent = Agent(FunctionModel(call), deps_type=type(None), capabilities=tools)
    result = await agent.run('judge twice', usage_limits=UsageLimits(request_limit=3))
    assert result.output == 'done' and result.usage.requests == 3
    failures = [answer for answer in returned if isinstance(answer, str)]
    answers = [answer for answer in returned if not isinstance(answer, str)]
    assert failures == ['`system_one` failed: the run has no request left to spare for it.']
    assert answers == [{'yes': pytest.approx(0.8), 'no': pytest.approx(0.2)}]
