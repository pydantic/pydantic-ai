"""The `decision_model` setting: a System One decision model for `smart_search`, compaction, and `system_one`."""

import io
from pathlib import Path

import pytest
from pydantic import BaseModel, JsonValue, ValidationError
from rich.console import Console
from termflow.tui.menu import MenuResult

from pydantic_ai import Agent
from pydantic_ai.exceptions import UnexpectedModelBehavior, UserError
from pydantic_ai.messages import (
    CompactionPart,
    ModelMessage,
    ModelResponse,
    TextPart,
    ToolCallPart,
    ToolReturnPart,
)
from pydantic_ai.models import Model
from pydantic_ai.models.decision import (
    ChoiceAnswer,
    ChoiceQuestion,
    DecisionAnswer,
    DecisionModel,
    DecisionModelSettings,
    DecisionRequest,
    DecisionResponse,
    NoulAnswer,
    NoulQuestion,
)
from pydantic_ai.models.function import AgentInfo, FunctionModel
from pydantic_ai.models.system_one import SystemOneModel
from pydantic_ai.models.test import TestModel
from pydantic_ai.providers import system_one as system_one_providers
from pydantic_ai.providers.system_one import SystemOneProvider
from pydantic_ai.usage import RunUsage, UsageLimits
from pydantic_ai_harness.compaction import (
    RelevanceCompaction,
    SlidingWindowCompaction,
    SummarizingCompaction,
    compact_now,
)
from pydantic_ai_harness.smart_search import SmartSearch
from pydantic_ai_pax.builtin_plugins.compaction import CompactionPlugin, CompactionSettings, build_chain
from pydantic_ai_pax.builtin_plugins.system_one import SystemOnePlugin
from pydantic_ai_pax.cli.command_context import CommandContext
from pydantic_ai_pax.config import Settings, resolve_settings
from pydantic_ai_pax.config.api_keys import save_key
from pydantic_ai_pax.config.settings_store import SettingsStore
from pydantic_ai_pax.models.model_options import model_options
from pydantic_ai_pax.models.resolver import ModelResolver
from pydantic_ai_pax.plugins import LoadedPlugin, Plugin, PluginHost, Transcript, collect
from pydantic_ai_pax.ui.menus.model_menu import model_settings_command
from tests.pax.menu_script import Script, make_context, pick, typed
from tests.pax.test_compaction import tool_rounds, two_turns

NAME = 'system-one:nimble'


class StubDecisionModel(DecisionModel[None]):
    """Answers yes with 0.8, and picks the first option with 0.7, the rest sharing what is left."""

    max_choice_options = 26
    max_score_levels = 26

    @property
    def model_name(self) -> str:
        return 'stub'

    @property
    def system(self) -> str:
        return 'stub'

    @property
    def base_url(self) -> str:
        return 'http://decisions.example'

    async def decide(self, request: DecisionRequest, model_settings: DecisionModelSettings) -> DecisionResponse:
        answers: dict[str, DecisionAnswer] = {}
        for name, question in request.questions.items():
            if isinstance(question, NoulQuestion):
                answers[name] = NoulAnswer(noul=0.8)
                continue
            assert isinstance(question, ChoiceQuestion)
            first, *rest = question.criteria
            probabilities = {first: 0.7, **{option: 0.3 / len(rest) for option in rest}}
            answers[name] = ChoiceAnswer(choice=first, confidence=0.4, probabilities=probabilities)
        return DecisionResponse(answers=answers, model_name=self.model_name)


def host(
    name: str,
    *,
    decision_model: str | None,
    judge: Model | str,
    conversation: Transcript | None = None,
    **settings: JsonValue,
) -> PluginHost[None]:
    async def resolve(model: str) -> Model | str:
        assert model == NAME
        return judge

    return PluginHost[None](
        name=name,
        console=Console(file=io.StringIO()),
        settings=dict(settings),
        conversation=conversation,
        setting=lambda key: {'decision_model': decision_model}[key],
        resolve_model=resolve,
    )


async def load(plugin: type[Plugin[BaseModel, None]], plugin_host: PluginHost[None]) -> LoadedPlugin[None]:
    loaded = plugin.from_host(plugin_host)
    await loaded.prepare()
    return collect(loaded)


def test_the_setting_takes_a_system_one_model_and_is_unset_by_default() -> None:
    assert Settings().decision_model is None
    assert resolve_settings({'decision_model': NAME}).decision_model == NAME
    assert (
        resolve_settings({'decision_model': 'system-one@lab:clm-latest'}).decision_model == 'system-one@lab:clm-latest'
    )
    with pytest.raises(ValidationError, match='String should match pattern'):
        resolve_settings({'decision_model': 'openai:gpt-5'})


def test_set_takes_the_model_as_text_and_null_turns_it_off(tmp_path: Path) -> None:
    store = SettingsStore(tmp_path / 'config.db')
    context = CommandContext(settings=store.load(), store=store, apply_setting=lambda key, settings: None)
    assert context.set_setting(['decision_model', NAME]) == 'Saved decision_model. Applies at next start or /reload.'
    assert context.setting('decision_model') == NAME
    assert store.load().decision_model == NAME
    context.set_setting(['decision_model', 'null'])
    assert context.setting('decision_model') is None


async def test_model_settings_opens_for_the_decision_model_without_adding_it(tmp_path: Path) -> None:
    context, _ = make_context(tmp_path)
    with pytest.raises(ValueError, match='Model not added'):
        await model_settings_command(context, [NAME])
    context.set_setting(['decision_model', NAME])
    script = Script(
        lists=[pick('base_url'), MenuResult(cancelled=True)], choices=[], texts=[typed('http://localhost:11434')]
    )
    assert 'Saved' in await model_settings_command(context, [NAME], runners=script.runners)
    assert context.store.model_settings(NAME) == {'base_url': 'http://localhost:11434'}
    assert NAME not in context.store.models()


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
    loaded = await load(SystemOnePlugin, host('system_one', decision_model=NAME, judge=NAME))
    assert isinstance(loaded.plugin, SystemOnePlugin) and isinstance(loaded.plugin.model, SystemOneModel)
    assert loaded.plugin.model.base_url == 'http://localhost:11434'


async def test_a_model_without_an_endpoint_fails_its_plugin_but_not_compaction(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv('SYSTEM_ONE_BASE_URL', raising=False)
    with pytest.raises(UserError, match=r'Or set base_url in /model settings system-one:nimble\.$'):
        await load(SystemOnePlugin, host('system_one', decision_model=NAME, judge=NAME))
    compaction = (await load(CompactionPlugin, host('compaction', decision_model=NAME, judge=NAME))).plugin
    assert isinstance(compaction, CompactionPlugin)
    assert [type(strategy) for strategy in compaction.chain.fallback_chain] == [
        SummarizingCompaction,
        SlidingWindowCompaction,
    ]


@pytest.mark.parametrize('setting', [False, True])
async def test_unset_adds_no_tools_and_keeps_the_compaction_chain(setting: bool) -> None:
    judge = StubDecisionModel()
    plugin_host = host('system_one', decision_model=None, judge=judge)
    if not setting:  # A host without Pax's settings, as `open_stock_agent` builds.
        plugin_host = PluginHost[None](name='system_one', console=Console(file=io.StringIO()), settings={})
    assert (await load(SystemOnePlugin, plugin_host)).capabilities == ()
    compaction = (await load(CompactionPlugin, host('compaction', decision_model=None, judge=judge))).plugin
    assert isinstance(compaction, CompactionPlugin)
    assert [type(strategy) for strategy in compaction.chain.fallback_chain] == [
        SummarizingCompaction,
        SlidingWindowCompaction,
    ]


async def test_set_adds_smart_search_and_the_system_one_tool_on_the_model() -> None:
    judge = StubDecisionModel()
    loaded = await load(SystemOnePlugin, host('system_one', decision_model=NAME, judge=judge))
    search, _ = loaded.capabilities
    assert isinstance(search, SmartSearch) and search.model is judge
    assert 'system_one' in await tool_names(loaded)


@pytest.mark.parametrize(
    ('strategy', 'chain'),
    [
        ('summarization', [RelevanceCompaction, SummarizingCompaction, SlidingWindowCompaction]),
        ('truncation', [RelevanceCompaction, SlidingWindowCompaction]),
    ],
)
async def test_set_puts_relevance_compaction_first_in_the_chain(strategy: str, chain: list[type[object]]) -> None:
    judge = StubDecisionModel()
    plugin_host = host('compaction', decision_model=NAME, judge=judge, strategy=strategy, protected_tokens=9000)
    compaction = (await load(CompactionPlugin, plugin_host)).plugin
    assert isinstance(compaction, CompactionPlugin)
    assert [type(strategy) for strategy in compaction.chain.fallback_chain] == chain
    relevance = compaction.chain.fallback_chain[0]
    assert isinstance(relevance, RelevanceCompaction)
    assert relevance.model is judge and relevance.keep_tokens == 9000
    assert (relevance.summarizer is not None) == (strategy == 'summarization')


async def tool_names(loaded: LoadedPlugin[None]) -> list[str]:
    names: list[str] = []

    def record(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        names.extend(tool.name for tool in info.function_tools)
        return ModelResponse(parts=[TextPart('done')])

    tools = [capability for capability in loaded.capabilities if not isinstance(capability, SmartSearch)]
    await Agent(FunctionModel(record), deps_type=type(None), capabilities=tools).run('hi')
    return names


async def ask(arguments: dict[str, JsonValue], *, usage: RunUsage | None = None) -> object:
    """Have a model call `system_one` once with `arguments`, and return what the tool returned.

    With `usage`, the run starts from it, under a limit 50 requests above it.
    """
    loaded = await load(SystemOnePlugin, host('system_one', decision_model=NAME, judge=StubDecisionModel()))
    returned: list[object] = []

    def call(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        for part in messages[-1].parts:
            if isinstance(part, ToolReturnPart):
                returned.append(part.content)
                return ModelResponse(parts=[TextPart('done')])
        return ModelResponse(parts=[ToolCallPart('system_one', arguments)])

    tools = [capability for capability in loaded.capabilities if not isinstance(capability, SmartSearch)]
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


@pytest.mark.usefixtures('allow_model_requests')  # The stub decision model sends nothing.
async def test_the_tool_runs_under_the_runs_own_limits() -> None:
    """Past 50 requests, the default limit of a run with none of its own, a call still answers."""
    answer = await ask({'text': 'x', 'question': 'Is it?'}, usage=RunUsage(requests=60))
    assert answer == {'yes': pytest.approx(0.8), 'no': pytest.approx(0.2)}


class BrokenDecisionModel(StubDecisionModel):
    """Answers every question with something the run cannot read."""

    judged: int = 0

    async def decide(self, request: DecisionRequest, model_settings: DecisionModelSettings) -> DecisionResponse:
        self.judged += 1
        raise UnexpectedModelBehavior('Invalid System One answer.')


@pytest.mark.usefixtures('allow_model_requests')  # The stub decision model sends nothing.
async def test_a_failed_judgment_falls_back_to_the_summary() -> None:
    judge = BrokenDecisionModel()
    settings = CompactionSettings(threshold=0.5, protected_tokens=1, context_window=1000)
    after = await compact_now(
        build_chain(settings, judge=judge), tool_rounds(6, 400), model=TestModel(custom_output_text='the gist')
    )
    assert judge.judged
    assert any(isinstance(part, CompactionPart) for message in after for part in message.parts)


@pytest.mark.usefixtures('allow_model_requests')  # The stub decision model sends nothing.
async def test_compact_summarizes_without_the_judge() -> None:
    """`RelevanceCompaction` keeps a history under its target, so `/compact` leaves it out and still summarizes."""
    judge = BrokenDecisionModel()
    transcript = Transcript(messages=two_turns(), model=TestModel(custom_output_text='the gist'))
    plugin_host = host('compaction', decision_model=NAME, judge=judge, conversation=transcript, protected_tokens=0)
    notice = await (await load(CompactionPlugin, plugin_host)).commands.execute_async('/compact')
    assert not judge.judged and notice is not None and notice.startswith('Compacted 4 messages down to 3')
    assert any(isinstance(part, CompactionPart) for message in transcript.messages for part in message.parts)


@pytest.mark.usefixtures('allow_model_requests')  # The stub decision model sends nothing.
async def test_a_single_option_asks_for_more() -> None:
    answer = await ask({'text': 'x', 'question': 'Which team?', 'options': ['billing']})
    assert isinstance(answer, str) and 'at least two options' in answer
