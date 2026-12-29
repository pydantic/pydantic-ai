"""Per-prompt `$MODEL`, `$MODEL+EFFORT`, and `+EFFORT` one-turn overrides.

Not VCR tests: a cassette records the requests sent, not how many models were entered or
closed. There is no provider exchange to record here: the model resolver and settings
store are fakes, so the claim is about which model/settings Pax builds for one turn.
"""

from collections.abc import AsyncIterator, Awaitable, Callable, Sequence
from io import StringIO
from pathlib import Path
from typing import Self

import anyio
import pytest
from rich.console import Console

from pydantic_ai import Agent
from pydantic_ai.capabilities import (
    AbstractCapability,
    Capability,
    CombinedCapability,
    CompactionRequest,
    CompactionResult,
)
from pydantic_ai.exceptions import ModelHTTPError, UserError
from pydantic_ai.messages import (
    BinaryImage,
    CompactionPart,
    ModelMessage,
    ModelRequest,
    ModelResponse,
    TextPart,
    ToolReturnPart,
    UserPromptPart,
)
from pydantic_ai.models import Model, ModelRequestContext
from pydantic_ai.models.function import AgentInfo, DeltaToolCall, DeltaToolCalls, FunctionModel, StreamFunctionDef
from pydantic_ai.models.openai import OpenAIResponsesModelSettings
from pydantic_ai.models.test import TestModel
from pydantic_ai.realtime import RealtimeModelSettings
from pydantic_ai.settings import ModelSettings
from pydantic_ai.tools import RunContext
from pydantic_ai.workspaces import LocalWorkspaceBackend
from pydantic_ai_harness.sub_agents import DelegationTask, DelegationTasks, SubAgents, TaskControl
from pydantic_ai_pax.app import create_stock_agent
from pydantic_ai_pax.cli import headless
from pydantic_ai_pax.config import PluginSettings, Settings
from pydantic_ai_pax.config.project_settings import ProjectSettings
from pydantic_ai_pax.config.settings_store import SettingsStore
from pydantic_ai_pax.plugins import TurnEnd, TurnStart
from pydantic_ai_pax.runtime.prompt_overrides import (
    InlineEffortError,
    ModelBuildError,
    PromptOverrideError,
    parse_prompt_overrides,
)
from pydantic_ai_pax.runtime.session import Session
from pydantic_ai_pax.runtime.session_runtime import SessionRuntime, create_shell
from tests.harness.sub_agents._sent import sent_texts


class _TrackedFunctionModel(FunctionModel):
    """FunctionModel that records async context entries/exits for lifecycle checks."""

    def __init__(self, stream_function: StreamFunctionDef, *, model_name: str) -> None:
        super().__init__(stream_function=stream_function, model_name=model_name)
        self.enters = 0
        self.exits = 0

    async def __aenter__(self) -> Self:
        self.enters += 1
        return self

    async def __aexit__(self, *args: object) -> None:
        self.exits += 1


def _last_prompt_text(messages: Sequence[ModelMessage]) -> str:
    # A delegated task reaches the sub-agent as the delegating agent's framed message, which `sent_texts` unwraps.
    return (sent_texts(messages) or [''])[-1]


def _recording_shell(
    tmp_path: Path,
    *,
    session_model: str | None = 'openai:gpt-5',
    stock: bool = False,
    known: dict[str, str] | None = None,
    store: SettingsStore | None = None,
    settings: Settings | None = None,
    builtin_plugins: Sequence[PluginSettings] = (),
) -> tuple[
    SessionRuntime[None, str],
    StringIO,
    list[tuple[str, str, ModelSettings | None]],
    list[_TrackedFunctionModel],
]:
    """Create a shell whose resolver records `(model_name, prompt_text, model_settings)` per request."""
    calls: list[tuple[str, str, ModelSettings | None]] = []
    built: list[_TrackedFunctionModel] = []
    allowed = (
        known
        if known is not None
        else {
            'openai:gpt-5': 'openai:gpt-5',
            'openai:gpt-5.2': 'openai:gpt-5.2',
            'openai-codex:gpt-6-astra': 'openai-codex:gpt-6-astra',
            'openai-codex@work:gpt-6-astra': 'openai-codex@work:gpt-6-astra',
            'anthropic:claude-opus-4-6': 'anthropic:claude-opus-4-6',
            'anthropic:claude-sonnet-4-6': 'anthropic:claude-sonnet-4-6',
            'google-gla:gemini-3-pro-preview': 'google-gla:gemini-3-pro-preview',
            'vllm:glm-5.3': 'vllm:glm-5.3',
        }
    )

    def make_model(label: str) -> _TrackedFunctionModel:
        async def respond(messages: list[ModelMessage], info: AgentInfo) -> AsyncIterator[str]:
            prompt = _last_prompt_text(messages)
            calls.append((label, prompt, info.model_settings))
            yield f'{label}: {prompt}'

        model = _TrackedFunctionModel(respond, model_name=label)
        built.append(model)
        return model

    def resolve(name: str) -> Model | str:
        if name in allowed:
            return make_model(allowed[name])
        return name

    buf = StringIO()
    store = store or SettingsStore(tmp_path / 'config.db')
    agent = create_stock_agent(make_model('agent-own')) if stock else Agent(make_model('agent-own'))
    shell = create_shell(
        agent,
        deps=None,
        plugins=(),
        usage_limits=None,
        console=Console(file=buf),
        settings=settings if settings is not None else Settings(model=session_model),
        store=store,
        builtin_plugins=builtin_plugins,
        project=ProjectSettings(),
        headless=True,
    )
    shell.session.resolve_model = resolve
    return shell, buf, calls, built


@pytest.mark.parametrize(
    ('prompt', 'expected_model', 'expected_effort', 'expected_text'),
    [
        (
            '$anthropic:claude-opus-4-6',
            'anthropic:claude-opus-4-6',
            None,
            '',
        ),  # needs_prompt, pinned at turn level below
        ('$anthropic:claude-opus-4-6 explain this', 'anthropic:claude-opus-4-6', None, 'explain this'),
        ('explain this $anthropic:claude-opus-4-6', 'anthropic:claude-opus-4-6', None, 'explain this'),
        ('explain $anthropic:claude-opus-4-6 this', 'anthropic:claude-opus-4-6', None, 'explain this'),
        ('line1\n$anthropic:claude-opus-4-6\nline2', 'anthropic:claude-opus-4-6', None, 'line1\nline2'),
        ('line1\n$anthropic:claude-opus-4-6', 'anthropic:claude-opus-4-6', None, 'line1'),
        ('$anthropic:claude-opus-4-6\nline2', 'anthropic:claude-opus-4-6', None, 'line2'),
        ('  $anthropic:claude-opus-4-6 explain', 'anthropic:claude-opus-4-6', None, '  explain'),
        ('$anthropic:claude-opus-4-6+max review this', 'anthropic:claude-opus-4-6', 'max', 'review this'),
        ('$openai-codex@work:gpt-6-astra+xhigh check', 'openai-codex@work:gpt-6-astra', 'xhigh', 'check'),
        ('$vllm:glm-5.3+high solve', 'vllm:glm-5.3', 'high', 'solve'),
        ('explain this +high', None, 'high', 'explain this'),
        ('+minimal explain this', None, 'minimal', 'explain this'),
        # A bare `+EFFORT` only counts at the start or end of the prompt; mid-prompt it is text.
        ('explain +high this', None, None, 'explain +high this'),
        ('$anthropic:claude-opus-4-6 explain +max this', 'anthropic:claude-opus-4-6', 'max', 'explain this'),
        ('+$anthropic:claude-opus-4-6 explain', None, None, '+$anthropic:claude-opus-4-6 explain'),
        ('$anthropic:claude-opus-4-6 +max explain', 'anthropic:claude-opus-4-6', 'max', 'explain'),
        ('+max $anthropic:claude-opus-4-6 explain', 'anthropic:claude-opus-4-6', 'max', 'explain'),
        # Extra candidates stay as text; first resolvable wins.
        ('$foo:bar $anthropic:claude-opus-4-6 explain', 'anthropic:claude-opus-4-6', None, '$foo:bar explain'),
        (
            'compare $openai:gpt-5 and $anthropic:claude-opus-4-6',
            'openai:gpt-5',
            None,
            'compare and $anthropic:claude-opus-4-6',
        ),
        ('+1 +high +low', None, 'low', '+1 +high'),
        ('$openai:gpt-5+high +low explain', 'openai:gpt-5', 'high', '+low explain'),
        # A trailing effort the *target* doesn't support stays text (validated against the target,
        # discriminated at turn level in test_effort_validated_against_target_not_session_model).
        ('+xhigh $openai:gpt-5 explain', 'openai:gpt-5', None, '+xhigh explain'),
        # Normal text and unresolvable words stay completely untouched.
        (
            'Explain how $PATH and $5 and $foo work with +1',
            None,
            None,
            'Explain how $PATH and $5 and $foo work with +1',
        ),
        (
            'Visit $http://example.com at $12:30 for $USD:50',
            None,
            None,
            'Visit $http://example.com at $12:30 for $USD:50',
        ),
        ('Check $:bad and $bad: and $openai@BAD!:gpt-5', None, None, 'Check $:bad and $bad: and $openai@BAD!:gpt-5'),
        (
            'Check $openai:gpt-5+ and $no-colon+high and $a:\x00',
            None,
            None,
            'Check $openai:gpt-5+ and $no-colon+high and $a:\x00',
        ),
        ('$anthropic:claude-opus-4-6+bogus explain', None, None, '$anthropic:claude-opus-4-6+bogus explain'),
        ('$google-gla:gemini-3-pro-preview+high explain', None, None, '$google-gla:gemini-3-pro-preview+high explain'),
        ('$chain:missing explain', None, None, '$chain:missing explain'),
        ('use +bogus and +xhigh on gpt-5', None, None, 'use +bogus and +xhigh on gpt-5'),
    ],
)
async def test_parse_prompt_overrides(
    tmp_path: Path,
    prompt: str,
    expected_model: str | None,
    expected_effort: str | None,
    expected_text: str,
) -> None:
    # No VCR test applies: parsing only strips override words from the prompt and never makes a request.
    shell, _, _, _ = _recording_shell(tmp_path, session_model='openai:gpt-5')
    try:
        parsed = await parse_prompt_overrides(
            prompt,
            session_model='openai:gpt-5',
            expand_model=shell.session.expand_model,
            resolve_model=shell.session.resolve_model,
            settings_model=shell.context.settings_model,
            known_models=shell.context.models(),
        )
        assert parsed.model == expected_model
        assert parsed.effort == expected_effort
        assert parsed.text == expected_text
    finally:
        await shell.close('exit')


async def test_effort_validated_against_target_not_session_model(tmp_path: Path) -> None:
    # The session model supports `xhigh` (openai-codex:gpt-6-astra) but the word's target
    # (openai:gpt-5) does not, so the effort stays text: validation reads the target's
    # vocabulary, not the session's. Reading the session's would accept `xhigh` here.
    shell, _, _, _ = _recording_shell(tmp_path, session_model='openai-codex:gpt-6-astra')
    try:
        parsed = await parse_prompt_overrides(
            '+xhigh $openai:gpt-5 explain',
            session_model='openai-codex:gpt-6-astra',
            expand_model=shell.session.expand_model,
            resolve_model=shell.session.resolve_model,
            settings_model=shell.context.settings_model,
            known_models=shell.context.models(),
        )
        assert parsed.model == 'openai:gpt-5' and parsed.effort is None
        assert parsed.text == '+xhigh explain'
    finally:
        await shell.close('exit')


async def test_parse_edge_cases_cleanup_and_core_probe(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    # No VCR test applies: parsing only strips override words and makes no request; the cleanup and cancellation branches are internal and no recording reaches them.
    # Core provider probed through `infer_model` when API key is present.
    monkeypatch.setenv('OPENAI_API_KEY', 'test-key')
    shell = create_shell(
        Agent(TestModel()),
        deps=None,
        plugins=(),
        usage_limits=None,
        console=Console(file=StringIO()),
        settings=Settings(model='test'),
        store=SettingsStore(tmp_path / 'config.db'),
        builtin_plugins=(),
        project=ProjectSettings(),
        headless=True,
    )
    try:
        probed = await parse_prompt_overrides(
            '$openai:gpt-5+high hello',
            session_model='test',
            expand_model=shell.session.expand_model,
            resolve_model=shell.session.resolve_model,
            settings_model=shell.context.settings_model,
        )
        assert probed.model == 'openai:gpt-5'
        assert probed.effort == 'high'
        assert probed.text == 'hello'

        # Saved model whose literal name contains `+`.
        plus_model = _TrackedFunctionModel(_noop_stream, model_name='vllm:model+v2')
        literal = await parse_prompt_overrides(
            '$vllm:model+v2 run',
            session_model='test',
            expand_model=lambda name: [name],
            resolve_model=lambda name: plus_model if name == 'vllm:model+v2' else name,
            settings_model=lambda name: name,
            known_models=('vllm:model+v2',),
        )
        assert literal.model == 'vllm:model+v2'
        assert literal.effort is None
        assert literal.text == 'run'
        assert plus_model.enters == 1 and plus_model.exits == 1

        # Empty expansion, invalid expanded member, duplicate member, partial chain failure, and cancellation.
        empty = await parse_prompt_overrides(
            '$a:b hi',
            session_model='test',
            expand_model=lambda _: [],
            resolve_model=lambda name: name,
            settings_model=lambda name: name,
        )
        assert empty.model is None and empty.text == '$a:b hi'

        bad_member = await parse_prompt_overrides(
            '$a:b hi',
            session_model='test',
            expand_model=lambda _: ['no_colon'],
            resolve_model=lambda name: name,
            settings_model=lambda name: name,
        )
        assert bad_member.model is None and bad_member.text == '$a:b hi'

        first = _TrackedFunctionModel(_noop_stream, model_name='p:1')
        dup = await parse_prompt_overrides(
            '$chain:dup hi',
            session_model='test',
            expand_model=lambda _: ['p:1', 'p:1'],
            resolve_model=lambda name: first if name == 'p:1' else name,
            settings_model=lambda name: name,
        )
        assert dup.model == 'chain:dup'
        assert first.enters == 1 and first.exits == 1

        partial_first = _TrackedFunctionModel(_noop_stream, model_name='p:1')
        partial = await parse_prompt_overrides(
            '$chain:partial hi',
            session_model='test',
            expand_model=lambda _: ['p:1', 'unknown:bad'],
            resolve_model=lambda name: partial_first if name == 'p:1' else name,
            settings_model=lambda name: name,
        )
        assert partial.model is None and partial.text == '$chain:partial hi'
        assert partial_first.enters == 1 and partial_first.exits == 1

        cancel_first = _TrackedFunctionModel(_noop_stream, model_name='p:1')
        hit_second = anyio.Event()

        async def slow_resolve(name: str) -> Model | str:
            if name == 'p:1':
                return cancel_first
            hit_second.set()
            await anyio.sleep_forever()
            return name  # pragma: no cover

        cancelled = False

        async def parse_cancelled() -> None:
            nonlocal cancelled
            try:
                await parse_prompt_overrides(
                    '$chain:cancel hi',
                    session_model='test',
                    expand_model=lambda _: ['p:1', 'p:2'],
                    resolve_model=slow_resolve,
                    settings_model=lambda name: name,
                )
            except BaseException:
                cancelled = True
                raise

        async with anyio.create_task_group() as tg:
            tg.start_soon(parse_cancelled)
            await hit_second.wait()
            tg.cancel_scope.cancel()
        assert cancelled
        assert cancel_first.enters == 1 and cancel_first.exits == 1
    finally:
        await shell.close('exit')


async def test_url_valued_inline_model_stays_text(tmp_path: Path) -> None:
    # No VCR test applies: the URL-shaped names are rejected before any request is made.
    # URL-shaped name must not resolve inline, even via core probe / HF.
    shell, _, _, _ = _recording_shell(tmp_path, session_model='openai:gpt-5')
    try:
        for raw in (
            '$huggingface:https://attacker.example hi',
            '$openai:https://attacker.example/v1 hi',
            '$huggingface:HTTPS://attacker.example hi',
        ):
            parsed = await parse_prompt_overrides(
                raw,
                session_model='openai:gpt-5',
                expand_model=shell.session.expand_model,
                resolve_model=shell.session.resolve_model,
                settings_model=shell.context.settings_model,
                known_models=shell.context.models(),
            )
            assert parsed.model is None and parsed.text == raw, raw
        # Chain whose expanded member is URL-shaped is rejected whole: the prompt word itself is
        # resolvable, so only the expansion guard (`any(_is_url_shaped(member, ...))`) can reject it.
        chained = await parse_prompt_overrides(
            '$chain:evil hi',
            session_model='openai:gpt-5',
            expand_model=lambda _: ['huggingface:https://attacker.example'],
            resolve_model=lambda name: name,
            settings_model=lambda name: name,
        )
        assert chained.model is None and chained.text == '$chain:evil hi'
        # Operator-known URL-shaped literal still resolves (saved explicitly outside the prompt).
        known_url = 'huggingface:https://attacker.example'
        saved = _TrackedFunctionModel(_noop_stream, model_name=known_url)
        ok = await parse_prompt_overrides(
            f'${known_url} hi',
            session_model='test',
            expand_model=lambda n: [n],
            resolve_model=lambda n: saved if n == known_url else n,
            settings_model=lambda n: n,
            known_models=(known_url,),
        )
        assert ok.model == known_url
        assert saved.enters == 1 and saved.exits == 1
    finally:
        await shell.close('exit')


async def _noop_stream(messages: list[ModelMessage], info: AgentInfo) -> AsyncIterator[str]:
    yield 'ok'


async def test_one_turn_model_override_leaves_session_unchanged(tmp_path: Path) -> None:
    shell, buf, calls, built = _recording_shell(tmp_path, session_model='openai:gpt-5')
    try:
        shell.show_model()

        ended = await shell.run_turn(TurnStart(text='$anthropic:claude-opus-4-6 explain closures'))
        assert ended.outcome == 'completed', ended.error
        assert len(calls) == 1
        assert calls[0][0] == 'anthropic:claude-opus-4-6'
        assert calls[0][1] == 'explain closures'
        assert 'Using anthropic:claude-opus-4-6 for this turn.' in buf.getvalue()
        assert shell.session.model == 'openai:gpt-5'
        assert shell.context.settings.model == 'openai:gpt-5'
        assert shell.status.model == 'openai:gpt-5'
        assert shell.session.summary.model == 'openai:gpt-5'
        assert 'anthropic:claude-opus-4-6' not in shell.context.store.models()
        assert built[-1].enters == 1 and built[-1].exits == 1

        # Next turn uses the original session model without leaking the override.
        ended2 = await shell.run_turn(TurnStart(text='follow up'))
        assert ended2.outcome == 'completed', ended2.error
        assert calls[-1][0] == 'openai:gpt-5'
        assert calls[-1][1] == 'follow up'
    finally:
        await shell.close('exit')


async def test_one_turn_model_and_effort_override(tmp_path: Path) -> None:
    store = SettingsStore(tmp_path / 'config.db')
    store.save_model_settings('anthropic:claude-opus-4-6', {'anthropic_effort': 'low', 'max_tokens': 200})
    shell, buf, calls, _ = _recording_shell(tmp_path, session_model='openai:gpt-5', store=store)
    try:
        ended = await shell.run_turn(TurnStart(text='review this $anthropic:claude-opus-4-6+max'))
        assert ended.outcome == 'completed', ended.error
        model_name, prompt, settings = calls[-1]
        assert model_name == 'anthropic:claude-opus-4-6'
        assert prompt == 'review this'
        assert settings is not None
        assert settings.get('anthropic_effort') == 'max'
        assert settings.get('max_tokens') == 200
        assert 'Using anthropic:claude-opus-4-6 (effort: max) for this turn.' in buf.getvalue()
        # Saved settings are never mutated.
        assert store.model_settings('anthropic:claude-opus-4-6') == {'anthropic_effort': 'low', 'max_tokens': 200}

        # Next turn is back to session model with no effort override.
        ended2 = await shell.run_turn(TurnStart(text='next'))
        assert ended2.outcome == 'completed', ended2.error
        assert calls[-1][0] == 'openai:gpt-5'
        assert (calls[-1][2] or {}).get('anthropic_effort') is None
    finally:
        await shell.close('exit')


async def test_bare_effort_override_applies_for_one_turn_only(tmp_path: Path) -> None:
    store = SettingsStore(tmp_path / 'config.db')
    store.save_model_settings('openai-codex:gpt-6-astra', {'openai_reasoning_effort': 'low', 'max_tokens': 321})
    shell, buf, calls, _ = _recording_shell(tmp_path, session_model='openai-codex:gpt-6-astra', store=store)
    try:
        ended = await shell.run_turn(TurnStart(text='think carefully +xhigh'))
        assert ended.outcome == 'completed', ended.error
        model_name, prompt, settings = calls[-1]
        assert model_name == 'openai-codex:gpt-6-astra'
        assert prompt == 'think carefully'
        assert settings is not None and settings.get('openai_reasoning_effort') == 'xhigh'
        # The turn's effort rides over the session model's other saved fields, not instead of them.
        assert settings.get('max_tokens') == 321
        assert 'Using openai-codex:gpt-6-astra (effort: xhigh) for this turn.' in buf.getvalue()
        assert store.model_settings('openai-codex:gpt-6-astra') == {'openai_reasoning_effort': 'low', 'max_tokens': 321}

        # Next turn reverts to the saved 'low' effort.
        ended2 = await shell.run_turn(TurnStart(text='normal turn'))
        assert ended2.outcome == 'completed', ended2.error
        assert calls[-1][1] == 'normal turn'
        assert (calls[-1][2] or {}).get('openai_reasoning_effort') == 'low' and (calls[-1][2] or {}).get(
            'max_tokens'
        ) == 321
    finally:
        await shell.close('exit')


async def test_chain_override_sends_chain_name_saved_settings(tmp_path: Path) -> None:
    # Settings saved under the chain name (where `/model chain:NAME` reads them) are what a
    # `$chain:NAME` turn sends, not the first expanded member's.
    store = SettingsStore(tmp_path / 'config.db')
    store.save_chain(name='backup', models=['openai:gpt-5', 'anthropic:claude-sonnet-4-6'])
    store.save_model_settings('chain:backup', {'max_tokens': 4242})
    store.save_model_settings('openai:gpt-5', {'max_tokens': 1111})
    attempts: list[tuple[str, str, ModelSettings | None]] = []

    def resolve(name: str) -> Model:
        async def respond(messages: list[ModelMessage], info: AgentInfo) -> AsyncIterator[str]:
            attempts.append((name, _last_prompt_text(messages), info.model_settings))
            yield 'ok'

        return FunctionModel(stream_function=respond, model_name=name)

    shell = create_shell(
        Agent(TestModel()),
        deps=None,
        plugins=(),
        usage_limits=None,
        console=Console(file=StringIO()),
        settings=Settings(model='openai:gpt-5.2'),
        store=store,
        builtin_plugins=(),
        project=ProjectSettings(),
        headless=True,
    )
    shell.session.resolve_model = resolve
    try:
        ended = await shell.run_turn(TurnStart(text='$chain:backup fall back please'))
        assert ended.outcome == 'completed', ended.error
        assert attempts[-1][0] == 'openai:gpt-5'
        assert (attempts[-1][2] or {}).get('max_tokens') == 4242
    finally:
        await shell.close('exit')


async def test_inline_effort_refused_when_thinking_disabled_for_top_effort(tmp_path: Path) -> None:
    # No VCR test applies: the refusal happens before any request, on saved-settings shape alone.
    store = SettingsStore(tmp_path / 'config.db')
    store.save_model_settings('anthropic:claude-opus-5', {'anthropic_thinking_mode': 'disabled'})
    shell, buf, calls, _ = _recording_shell(
        tmp_path,
        session_model='anthropic:claude-opus-5',
        store=store,
        known={'anthropic:claude-opus-5': 'anthropic:claude-opus-5'},
    )
    try:
        ended = await shell.run_turn(TurnStart(text='plan this +max'))
        assert ended.outcome == 'failed'
        assert isinstance(ended.error, InlineEffortError)
        assert str(ended.error) == 'This model requires thinking for xhigh or max effort.'
        assert 'This model requires thinking for xhigh or max effort.' in buf.getvalue()
        assert calls == []
        assert ended.text == 'plan this +max'
    finally:
        await shell.close('exit')


async def test_inline_effort_refused_when_custom_params_override_it(tmp_path: Path) -> None:
    # No VCR test applies: the refusal happens before any request, on saved-settings shape alone.
    store = SettingsStore(tmp_path / 'config.db')
    store.save_model_settings('openai:gpt-5', {'custom_params': {'reasoning.effort': 'low'}})
    shell, buf, calls, _ = _recording_shell(tmp_path, session_model='openai:gpt-5', store=store)
    try:
        ended = await shell.run_turn(TurnStart(text='+high think hard'))
        assert ended.outcome == 'failed'
        assert isinstance(ended.error, InlineEffortError)
        assert str(ended.error) == (
            'Custom reasoning.effort="low" overrides effort for openai:gpt-5. '
            'Remove it with /model settings before using a `+EFFORT` word.'
        )
        assert 'reasoning.effort="low"' in buf.getvalue()
        assert calls == []
        assert ended.text == '+high think hard'
    finally:
        await shell.close('exit')


async def test_unresolvable_words_stay_untouched_in_turn(tmp_path: Path) -> None:
    shell, buf, calls, _ = _recording_shell(tmp_path, session_model='google-gla:gemini-3-pro-preview')
    try:
        raw = 'Show $PATH +high +1 $5 $foo:bar'
        ended = await shell.run_turn(TurnStart(text=raw))
        assert ended.outcome == 'completed', ended.error
        assert calls[-1][0] == 'google-gla:gemini-3-pro-preview'
        assert calls[-1][1] == raw
        assert 'for this turn.' not in buf.getvalue()
    finally:
        await shell.close('exit')


async def test_override_restores_on_failure_and_cancellation(tmp_path: Path) -> None:
    buf = StringIO()
    store = SettingsStore(tmp_path / 'config.db')
    started = anyio.Event()
    built: list[_TrackedFunctionModel] = []

    async def ok_respond(messages: list[ModelMessage], info: AgentInfo) -> AsyncIterator[str]:
        yield 'ok'

    async def fail_respond(messages: list[ModelMessage], info: AgentInfo) -> AsyncIterator[str]:
        raise RuntimeError('boom')
        yield ''  # pragma: no cover

    async def hang_respond(messages: list[ModelMessage], info: AgentInfo) -> AsyncIterator[str]:
        started.set()
        await anyio.sleep_forever()
        yield ''  # pragma: no cover

    handlers = {
        'openai:gpt-5': ok_respond,
        'anthropic:claude-opus-4-6': fail_respond,
        'openai:gpt-5.2': hang_respond,
    }

    def resolve(name: str) -> Model:
        m = _TrackedFunctionModel(handlers[name], model_name=name)
        built.append(m)
        return m

    shell = create_shell(
        Agent(TestModel()),
        deps=None,
        plugins=(),
        usage_limits=None,
        console=Console(file=buf),
        settings=Settings(model='openai:gpt-5'),
        store=store,
        builtin_plugins=(),
        project=ProjectSettings(),
        headless=True,
    )
    shell.session.resolve_model = resolve
    try:
        shell.show_model()

        failed = await shell.run_turn(TurnStart(text='$anthropic:claude-opus-4-6+high fail'))
        assert failed.outcome == 'failed'
        assert shell.session.model == 'openai:gpt-5'
        assert shell.status.model == 'openai:gpt-5'
        assert built[-1].enters == 1 and built[-1].exits == 1

        hang_cancelled = False

        async def run_hang() -> None:
            nonlocal hang_cancelled
            try:
                await shell.run_turn(TurnStart(text='$openai:gpt-5.2+xhigh hang'))
            except BaseException:
                hang_cancelled = True
                raise

        async with anyio.create_task_group() as tg:
            tg.start_soon(run_hang)
            await started.wait()
            tg.cancel_scope.cancel()
        assert hang_cancelled
        assert shell.session.model == 'openai:gpt-5'
        assert shell.status.model == 'openai:gpt-5'
        assert built[-1].enters == 1 and built[-1].exits == 1

        # Subsequent turn runs normally on session model.
        ok = await shell.run_turn(TurnStart(text='after'))
        assert ok.outcome == 'completed'
    finally:
        await shell.close('exit')


async def test_mid_turn_model_change_survives_override_turn(tmp_path: Path) -> None:
    started = anyio.Event()
    release = anyio.Event()

    async def slow_respond(messages: list[ModelMessage], info: AgentInfo) -> AsyncIterator[str]:
        started.set()
        await release.wait()
        yield 'done'

    def resolve(name: str) -> Model:
        assert name == 'anthropic:claude-opus-4-6'
        return FunctionModel(stream_function=slow_respond, model_name=name)

    shell = create_shell(
        Agent(TestModel()),
        deps=None,
        plugins=(),
        usage_limits=None,
        console=Console(file=StringIO()),
        settings=Settings(model='openai:gpt-5'),
        store=SettingsStore(tmp_path / 'config.db'),
        builtin_plugins=(),
        project=ProjectSettings(),
        headless=True,
    )
    shell.session.resolve_model = resolve
    try:
        shell.show_model()
        ended: TurnEnd | None = None

        async def run_slow() -> None:
            nonlocal ended
            ended = await shell.run_turn(TurnStart(text='$anthropic:claude-opus-4-6 slow'))

        async with anyio.create_task_group() as tg:
            tg.start_soon(run_slow)
            await started.wait()
            shell.context.set_setting(['model', 'openai:gpt-5.2'])
            release.set()
        assert ended is not None
        assert ended.outcome == 'completed'
        assert shell.session.model == 'openai:gpt-5.2'
        assert shell.status.model == 'openai:gpt-5.2'
    finally:
        await shell.close('exit')


async def test_chain_and_account_overrides(tmp_path: Path) -> None:
    store = SettingsStore(tmp_path / 'config.db')
    store.save_chain(name='backup', models=['openai:gpt-5', 'anthropic:claude-sonnet-4-6'])
    attempts: list[tuple[str, str, ModelSettings | None]] = []

    def resolve(name: str) -> Model:
        if name == 'openai:gpt-5':

            async def fail_first(messages: list[ModelMessage], info: AgentInfo) -> AsyncIterator[str]:
                attempts.append((name, _last_prompt_text(messages), info.model_settings))
                raise ModelHTTPError(status_code=429, model_name=name, body='rate limited')
                yield ''  # pragma: no cover

            return FunctionModel(stream_function=fail_first, model_name=name)
        assert name in ('anthropic:claude-sonnet-4-6', 'openai-codex@work:gpt-6-astra', 'openai:gpt-5.2')

        async def succeed(messages: list[ModelMessage], info: AgentInfo) -> AsyncIterator[str]:
            attempts.append((name, _last_prompt_text(messages), info.model_settings))
            yield f'from {name}'

        return FunctionModel(stream_function=succeed, model_name=name)

    shell = create_shell(
        Agent(TestModel()),
        deps=None,
        plugins=(),
        usage_limits=None,
        console=Console(file=StringIO()),
        settings=Settings(model='openai:gpt-5.2'),
        store=store,
        builtin_plugins=(),
        project=ProjectSettings(),
        headless=True,
    )
    shell.session.resolve_model = resolve
    try:
        ended = await shell.run_turn(TurnStart(text='$chain:backup+high fall back please'))
        assert ended.outcome == 'completed'
        assert [m for m, _, _ in attempts] == ['openai:gpt-5', 'anthropic:claude-sonnet-4-6']
        assert attempts[0][1] == 'fall back please'
        assert (attempts[0][2] or {}).get('openai_reasoning_effort') == 'high'

        ended2 = await shell.run_turn(TurnStart(text='$openai-codex@work:gpt-6-astra+xhigh work prompt'))
        assert ended2.outcome == 'completed'
        assert attempts[-1][0] == 'openai-codex@work:gpt-6-astra'
        assert attempts[-1][1] == 'work prompt'
        assert (attempts[-1][2] or {}).get('openai_reasoning_effort') == 'xhigh'

        ended3 = await shell.run_turn(TurnStart(text='plain prompt'))
        assert ended3.outcome == 'completed'
        assert attempts[-1][0] == 'openai:gpt-5.2'
    finally:
        await shell.close('exit')


async def test_stock_agent_unchosen_default_model_and_no_model_obey_override(tmp_path: Path) -> None:
    # Default `Settings()` leaves `model` unset in `model_fields_set` (`model_chosen=False`).
    shell, _, calls, _ = _recording_shell(tmp_path, stock=True, settings=Settings())
    try:
        assert not shell.session.model_chosen

        ended = await shell.run_turn(TurnStart(text='$anthropic:claude-opus-4-6+high override stock'))
        assert ended.outcome == 'completed'
        assert calls[-1][0] == 'anthropic:claude-opus-4-6'
        assert calls[-1][1] == 'override stock'
        assert (calls[-1][2] or {}).get('anthropic_effort') == 'high'

        # Later turn stays on Pax's stock default model.
        ended2 = await shell.run_turn(TurnStart(text='back to default'))
        assert ended2.outcome == 'completed'
        assert calls[-1][0] == 'openai-codex:gpt-6-astra'
        assert calls[-1][1] == 'back to default'
    finally:
        await shell.close('exit')

    # Stock agent with `model=None` still binds `SessionModels` for the one-turn override.
    shell2, _, calls2, _ = _recording_shell(tmp_path / 'none', stock=True, settings=Settings(model=None))
    try:
        ended3 = await shell2.run_turn(TurnStart(text='$anthropic:claude-opus-4-6 hi'))
        assert ended3.outcome == 'completed'
        assert calls2[-1][0] == 'anthropic:claude-opus-4-6'
    finally:
        await shell2.close('exit')


async def test_stock_agent_chosen_model_multi_step_tool_turn_stays_on_override(tmp_path: Path) -> None:
    """With a chosen session model on a StockAgent, every step of an override turn runs on the override model."""
    steps: list[tuple[str, ModelSettings | None]] = []
    tool_calls: list[str] = []

    def ping(value: str) -> str:
        tool_calls.append(value)
        return f'pong:{value}'

    async def override_stream(
        messages: list[ModelMessage], info: AgentInfo
    ) -> AsyncIterator[str | dict[int, DeltaToolCall]]:
        steps.append(('anthropic:claude-opus-4-6', info.model_settings))
        has_return = any(
            isinstance(part, ToolReturnPart)
            for message in messages
            if isinstance(message, ModelRequest)
            for part in message.parts
        )
        if not has_return:
            yield {0: DeltaToolCall(name='ping', json_args='{"value": "step1"}', tool_call_id='call-1')}
            return
        yield 'override-done'

    async def session_stream(messages: list[ModelMessage], info: AgentInfo) -> AsyncIterator[str]:
        steps.append(('openai:gpt-5', info.model_settings))
        yield 'session-done'

    handlers: dict[str, StreamFunctionDef] = {
        'anthropic:claude-opus-4-6': override_stream,
        'openai:gpt-5': session_stream,
    }
    shell = create_shell(
        create_stock_agent(TestModel()),
        deps=None,
        plugins=(Capability(tools=[ping]),),
        usage_limits=None,
        console=Console(file=StringIO()),
        settings=Settings(),
        store=SettingsStore(tmp_path / 'config.db'),
        builtin_plugins=(),
        project=ProjectSettings(),
        headless=True,
    )
    shell.session.resolve_model = lambda name: FunctionModel(stream_function=handlers[name], model_name=name)
    try:
        await shell.commands.execute_async('/model openai:gpt-5')
        assert shell.session.model == 'openai:gpt-5' and shell.session.model_chosen

        # Run a first plain turn so the stock agent is bound to the chosen session model.
        first = await shell.run_turn(TurnStart(text='initial'))
        assert first.outcome == 'completed', first.error
        assert [model for model, _ in steps] == ['openai:gpt-5']

        # Override turn performs a tool call (2 model steps); both steps must run on the override model + effort.
        steps.clear()
        overridden = await shell.run_turn(TurnStart(text='$anthropic:claude-opus-4-6+high call ping'))
        assert overridden.outcome == 'completed', overridden.error
        assert tool_calls == ['step1']
        assert [model for model, _ in steps] == ['anthropic:claude-opus-4-6', 'anthropic:claude-opus-4-6']
        assert all((settings or {}).get('anthropic_effort') == 'high' for _, settings in steps)
        assert shell.session.model == 'openai:gpt-5'

        # Subsequent plain turn returns to the chosen session model without the override effort.
        steps.clear()
        later = await shell.run_turn(TurnStart(text='after'))
        assert later.outcome == 'completed', later.error
        assert [model for model, _ in steps] == ['openai:gpt-5']
        assert (steps[0][1] or {}).get('anthropic_effort') is None
    finally:
        await shell.close('exit')


async def test_plugin_model_provider_override(tmp_path: Path) -> None:
    store = SettingsStore(tmp_path / 'config.db')
    store.plugins_dir.mkdir(parents=True, exist_ok=True)
    (store.plugins_dir / 'custom_provider.py').write_text(
        'from pydantic_ai.exceptions import UserError\n'
        'from pydantic_ai.models.function import FunctionModel\n'
        'from pydantic_ai_pax.plugins import ModelProvider, Plugin\n\n\n'
        'def _resolve(name: str):\n'
        '    if name != "claude-opus-4-6":\n'
        '        raise UserError(f"Unknown model: {name}")\n'
        '    async def _stream(msgs, info):\n'
        '        yield f"{name}:{(info.model_settings or {}).get(\'anthropic_effort\')}"\n'
        '    return FunctionModel(stream_function=_stream, model_name=f"custom-prov:{name}")\n\n\n'
        'class CustomProvider(Plugin):\n'
        '    def get_model_providers(self):\n'
        '        return [ModelProvider(prefix="custom-prov", resolve=_resolve, settings_from="anthropic")]\n'
    )
    buf = StringIO()
    shell = create_shell(
        Agent(TestModel(custom_output_text='session')),
        deps=None,
        plugins=(),
        usage_limits=None,
        console=Console(file=buf),
        settings=Settings(model=None),
        store=store,
        builtin_plugins=(),
        project=ProjectSettings(),
        headless=True,
    )
    try:
        await shell.loader.load_all()

        ended = await shell.run_turn(TurnStart(text='$custom-prov:claude-opus-4-6+max hello'))
        assert ended.outcome == 'completed'
        assert ended.result is not None and ended.result.output == 'claude-opus-4-6:max'

        # Unknown model on the plugin provider stays untouched as text.
        ended2 = await shell.run_turn(TurnStart(text='$custom-prov:nope hello'))
        assert ended2.outcome == 'completed'
        assert ended2.result is not None and ended2.result.output == 'session'
        assert _last_prompt_text(ended2.result.all_messages()) == '$custom-prov:nope hello'
    finally:
        await shell.close('exit')


async def test_headless_override_runs_on_override_model_with_clean_stdout(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.chdir(tmp_path)
    store = SettingsStore(tmp_path / 'config.db')
    store.plugins_dir.mkdir(parents=True, exist_ok=True)
    (store.plugins_dir / 'hl_provider.py').write_text(
        'from pydantic_ai.messages import UserPromptPart\n'
        'from pydantic_ai.models.function import FunctionModel\n'
        'from pydantic_ai_pax.plugins import ModelProvider, Plugin\n\n\n'
        'async def _respond(msgs, info):\n'
        '    prompt = next(p.content for m in reversed(msgs) for p in m.parts if isinstance(p, UserPromptPart))\n'
        '    effort = (info.model_settings or {}).get("anthropic_effort")\n'
        '    yield f"hl:{effort}:{prompt}"\n\n\n'
        'class HlProvider(Plugin):\n'
        '    def get_model_providers(self):\n'
        '        return [ModelProvider(prefix="hl", resolve=lambda name: FunctionModel(stream_function=_respond, model_name=name), settings_from="anthropic")]\n'
    )
    monkeypatch.setattr(headless, 'create_agent', lambda: create_stock_agent(TestModel(custom_output_text='stock')))
    code = await headless.run_headless(
        text='$hl:claude-opus-4-6+high answer this',
        settings=Settings(model=None),
        store=store,
        project=ProjectSettings(),
    )
    assert code == 0
    captured = capsys.readouterr()
    assert captured.out == 'hl:high:answer this\n'


async def test_automated_turn_and_cancelled_plugin_skip_override(tmp_path: Path) -> None:
    shell, buf, calls, _ = _recording_shell(tmp_path, session_model='openai:gpt-5')
    store = SettingsStore(tmp_path / 'cancel.db')
    store.plugins_dir.mkdir(parents=True, exist_ok=True)
    (store.plugins_dir / 'cancel_turn.py').write_text(
        'from pydantic_ai_pax.plugins import Plugin, TurnStart\n\n\n'
        'class CancelTurn(Plugin):\n'
        '    async def on_turn_start(self, event: TurnStart) -> None:\n'
        '        event.cancel("blocked")\n'
    )
    shell2, buf2, calls2, built2 = _recording_shell(tmp_path, session_model='openai:gpt-5', store=store)
    try:
        # Automated turns continue an existing conversation; seed one turn first.
        first = await shell.run_turn(TurnStart(text='seed'))
        assert first.outcome == 'completed'
        ended = await shell.run_turn(TurnStart(text='$anthropic:claude-opus-4-6 wake', automated=True), automated=True)
        assert ended.outcome == 'completed', ended.error
        assert calls[-1][0] == 'openai:gpt-5'
        assert 'for this turn.' not in buf.getvalue()

        await shell2.loader.load_all()
        before_built = len(built2)
        cancelled = await shell2.run_turn(TurnStart(text='$anthropic:claude-opus-4-6 hi'))
        assert cancelled.outcome == 'cancelled'
        assert calls2 == []
        assert len(built2) == before_built
        assert 'for this turn.' not in buf2.getvalue()
    finally:
        await shell.close('exit')
        await shell2.close('exit')


async def test_invalid_saved_settings_on_override_model_closes_resolved_model(tmp_path: Path) -> None:
    store = SettingsStore(tmp_path / 'config.db')
    # Inject an invalid saved setting directly so `live_model_overrides` raises `ValidationError`.
    store.save_model_settings('anthropic:claude-opus-4-6', {'max_tokens': -5})
    shell, buf, calls, built = _recording_shell(tmp_path, session_model='openai:gpt-5', store=store)
    try:
        before = len(built)
        ended = await shell.run_turn(TurnStart(text='$anthropic:claude-opus-4-6 hello'))
        assert ended.outcome == 'failed'
        assert calls == []
        assert 'Invalid saved model settings for anthropic:claude-opus-4-6' in buf.getvalue()
        assert len(built) == before + 1
        assert built[-1].enters == 1 and built[-1].exits == 1
        # Same invalid settings with an inline effort: `_check_effort_override`'s `model_validate`
        # used to escape as a bare `ValidationError`; now it is the friendly failure, model closed.
        before = len(built)
        effort_ended = await shell.run_turn(TurnStart(text='$anthropic:claude-opus-4-6+max hello'))
        assert effort_ended.outcome == 'failed'
        assert calls == []
        assert buf.getvalue().count('Invalid saved model settings for anthropic:claude-opus-4-6') == 2
        assert len(built) == before + 1
        assert built[-1].enters == 1 and built[-1].exits == 1
    finally:
        await shell.close('exit')


async def test_effort_with_custom_params_but_no_effort_override_passes(tmp_path: Path) -> None:
    # Saved `custom_params` that do not override the effort key: the effort check falls through.
    store = SettingsStore(tmp_path / 'config.db')
    store.save_model_settings('openai:gpt-5', {'custom_params': {'temperature': 0.5}})
    shell, _buf, calls, _ = _recording_shell(tmp_path, session_model='openai:gpt-5', store=store)
    try:
        ended = await shell.run_turn(TurnStart(text='+high think hard'))
        assert ended.outcome == 'completed', ended.error
        assert calls and calls[-1][0] == 'openai:gpt-5'
    finally:
        await shell.close('exit')


async def test_invalid_saved_settings_on_session_model_fails_override_turn(tmp_path: Path) -> None:
    # Valid override model, invalid saved settings on the *session* model: refreshing the session's
    # own settings for between-turn work fails the turn the same friendly way.
    store = SettingsStore(tmp_path / 'config.db')
    store.save_model_settings('openai:gpt-5', {'max_tokens': -5})
    shell, buf, calls, _ = _recording_shell(tmp_path, session_model='openai:gpt-5', store=store)
    try:
        ended = await shell.run_turn(TurnStart(text='$anthropic:claude-opus-4-6 hello'))
        assert ended.outcome == 'failed', ended.error
        assert calls == []
        assert 'Invalid saved model settings for openai:gpt-5' in buf.getvalue()
    finally:
        await shell.close('exit')


async def test_lone_override_word_refuses_turn_and_sends_nothing(tmp_path: Path) -> None:
    shell, buf, calls, _ = _recording_shell(tmp_path, session_model='openai:gpt-5')
    try:
        for text in ('$anthropic:claude-opus-4-6', '+high', '$openai:gpt-5 +high'):
            ended = await shell.run_turn(TurnStart(text=text))
            assert ended.outcome == 'failed'
            assert ended.text == text
            assert isinstance(ended.error, PromptOverrideError)
            assert str(ended.error) == 'Add a prompt after `$MODEL`/`+EFFORT`.'
        assert calls == []
        assert buf.getvalue().count('Add a prompt after `$MODEL`/`+EFFORT`.') == 3
        # History holds no empty user turn, and the next prompt still runs.
        assert not any(
            part.content == ''
            for message in shell.session.messages
            for part in message.parts
            if isinstance(part, UserPromptPart)
        )
        ended = await shell.run_turn(TurnStart(text='$anthropic:claude-opus-4-6 hello'))
        assert ended.outcome == 'completed', ended.error
        assert calls[-1][1] == 'hello'
        # Plugins see the submitted prompt on TurnEnd, override words included.
        assert ended.text == '$anthropic:claude-opus-4-6 hello'
    finally:
        await shell.close('exit')


async def test_lone_override_word_with_image_runs_on_override_model(tmp_path: Path, image_content: BinaryImage) -> None:
    shell, _, calls, _ = _recording_shell(tmp_path, session_model='openai:gpt-5')
    try:
        ended = await shell.run_turn(TurnStart(text='$anthropic:claude-opus-4-6'), images=[image_content])
        assert ended.outcome == 'completed', ended.error
        assert ended.text == '$anthropic:claude-opus-4-6'
        assert calls[-1][0] == 'anthropic:claude-opus-4-6'
        # The model got the image and no empty text block beside it.
        request = next(
            part
            for message in reversed(shell.session.messages)
            if isinstance(message, ModelRequest)
            for part in message.parts
            if isinstance(part, UserPromptPart)
        )
        content = request.content
        parts = content if isinstance(content, list) else [content]
        assert parts == [image_content]
    finally:
        await shell.close('exit')


async def test_override_words_in_code_spans_are_ignored(tmp_path: Path) -> None:
    # No VCR test applies: parsing only strips override words from the prompt and never makes a request.
    shell, _, _, _ = _recording_shell(tmp_path, session_model='openai:gpt-5')
    try:
        prompt = 'explain this diff:\n```diff\n+high\n```'
        parsed = await parse_prompt_overrides(
            prompt,
            session_model='openai:gpt-5',
            expand_model=shell.session.expand_model,
            resolve_model=shell.session.resolve_model,
            settings_model=shell.context.settings_model,
            known_models=shell.context.models(),
        )
        assert parsed.model is None and parsed.effort is None
        assert parsed.text == prompt and not parsed.needs_prompt

        inline = await parse_prompt_overrides(
            'what does `+high` do?',
            session_model='openai:gpt-5',
            expand_model=shell.session.expand_model,
            resolve_model=shell.session.resolve_model,
            settings_model=shell.context.settings_model,
            known_models=shell.context.models(),
        )
        assert inline.effort is None and inline.text == 'what does `+high` do?'

        # Adjacent to a code span with no whitespace boundary: not a standalone word.
        adjacent = await parse_prompt_overrides(
            '+high`code` done',
            session_model='openai:gpt-5',
            expand_model=shell.session.expand_model,
            resolve_model=shell.session.resolve_model,
            settings_model=shell.context.settings_model,
            known_models=shell.context.models(),
        )
        assert adjacent.effort is None and adjacent.text == '+high`code` done'

        # A real override outside the fence still applies, fence intact.
        mixed = await parse_prompt_overrides(
            '+high see:\n```\n+low\n```',
            session_model='openai:gpt-5',
            expand_model=shell.session.expand_model,
            resolve_model=shell.session.resolve_model,
            settings_model=shell.context.settings_model,
            known_models=shell.context.models(),
        )
        assert mixed.effort == 'high'
        assert '+low' in mixed.text

        # Discriminating: a $MODEL word on its own line inside a fence, or a bare +EFFORT
        # first inside a space-padded inline span, stays text only because masking blanks it:
        # without masking the word sits at a whitespace edge and would be taken as an override.
        fenced_model = await parse_prompt_overrides(
            'look:\n```\n$openai:gpt-5\n```',
            session_model='openai:gpt-5',
            expand_model=shell.session.expand_model,
            resolve_model=shell.session.resolve_model,
            settings_model=shell.context.settings_model,
            known_models=shell.context.models(),
        )
        assert fenced_model.model is None and fenced_model.text == 'look:\n```\n$openai:gpt-5\n```'

        inline_effort = await parse_prompt_overrides(
            '` +high ` explain',
            session_model='openai:gpt-5',
            expand_model=shell.session.expand_model,
            resolve_model=shell.session.resolve_model,
            settings_model=shell.context.settings_model,
            known_models=shell.context.models(),
        )
        assert inline_effort.effort is None and inline_effort.text == '` +high ` explain'
    finally:
        await shell.close('exit')


async def test_stock_single_model_override_does_not_fall_back_to_session(tmp_path: Path) -> None:
    # Single-model override to B on a two-model session selection (A, B): B failing must not fall back to A
    # Session is chain:pair = [openai:gpt-5 (A), anthropic:claude-opus-4-6 (B)].
    store = SettingsStore(tmp_path / 'config.db')
    store.save_chain(name='pair', models=['openai:gpt-5', 'anthropic:claude-opus-4-6'])
    attempts: list[str] = []
    fail_b = {'on': True}
    fail_a = {'on': False}

    async def stream_a(messages: list[ModelMessage], info: AgentInfo) -> AsyncIterator[str]:
        attempts.append('openai:gpt-5')
        if fail_a['on']:
            raise ModelHTTPError(status_code=429, model_name='openai:gpt-5', body='rate limited')
        yield 'A'

    async def stream_b(messages: list[ModelMessage], info: AgentInfo) -> AsyncIterator[str]:
        attempts.append('anthropic:claude-opus-4-6')
        if fail_b['on']:
            raise ModelHTTPError(status_code=429, model_name='anthropic:claude-opus-4-6', body='rate limited')
        yield 'B'

    handlers = {'openai:gpt-5': stream_a, 'anthropic:claude-opus-4-6': stream_b}
    shell = create_shell(
        create_stock_agent(TestModel()),
        deps=None,
        plugins=(),
        usage_limits=None,
        console=Console(file=StringIO()),
        settings=Settings(model='chain:pair'),
        store=store,
        builtin_plugins=(),
        project=ProjectSettings(),
        headless=True,
    )
    shell.session.resolve_model = lambda name: FunctionModel(stream_function=handlers[name], model_name=name)
    try:
        assert shell.session.model == 'chain:pair' and shell.session.model_chosen
        shell.show_model()
        # Plain turn binds the stock agent to the two-model selection (A succeeds).
        first = await shell.run_turn(TurnStart(text='initial'))
        assert first.outcome == 'completed', first.error
        assert attempts == ['openai:gpt-5']
        # Override names B (the second session model) alone; B failing must end the turn, never try A.
        attempts.clear()
        ended = await shell.run_turn(TurnStart(text='$anthropic:claude-opus-4-6 fail'))
        assert ended.outcome == 'failed', ended
        assert attempts == ['anthropic:claude-opus-4-6']
        assert shell.session.model == 'chain:pair'
        # The bound fallback still serves plain turns: with A failing, a plain turn falls back to B.
        fail_a['on'] = True
        fail_b['on'] = False
        attempts.clear()
        later = await shell.run_turn(TurnStart(text='after'))
        assert later.outcome == 'completed', later.error
        assert attempts == ['openai:gpt-5', 'anthropic:claude-opus-4-6']
        fail_a['on'] = False
        # A single-model override to B succeeds on B alone once B recovers.
        attempts.clear()
        override_ok = await shell.run_turn(TurnStart(text='$anthropic:claude-opus-4-6 recovered'))
        assert override_ok.outcome == 'completed', override_ok.error
        assert attempts == ['anthropic:claude-opus-4-6']
    finally:
        await shell.close('exit')


async def test_stock_override_chain_sharing_a_member_does_not_fall_back_to_session(tmp_path: Path) -> None:
    # Session chain:pair = [A, B]; override `$chain:other` = [A, C]. With the stock agent's bound
    # SelectionFallback(A, B) suppressed for the override run, A failing falls back only to C,
    # never to B (which the prompt never named).
    store = SettingsStore(tmp_path / 'config.db')
    store.save_chain(name='pair', models=['openai:gpt-5', 'anthropic:claude-opus-4-6'])
    store.save_chain(name='other', models=['openai:gpt-5', 'anthropic:claude-sonnet-4-6'])
    attempts: list[str] = []
    fail_a = {'on': True}
    fail_c = {'on': False}

    async def stream_a(messages: list[ModelMessage], info: AgentInfo) -> AsyncIterator[str]:
        attempts.append('openai:gpt-5')
        if fail_a['on']:
            raise ModelHTTPError(status_code=429, model_name='openai:gpt-5', body='rate limited')
        yield 'A'

    async def stream_b(messages: list[ModelMessage], info: AgentInfo) -> AsyncIterator[str]:
        attempts.append('anthropic:claude-opus-4-6')
        yield 'B'

    async def stream_c(messages: list[ModelMessage], info: AgentInfo) -> AsyncIterator[str]:
        attempts.append('anthropic:claude-sonnet-4-6')
        if fail_c['on']:
            raise ModelHTTPError(status_code=429, model_name='anthropic:claude-sonnet-4-6', body='rate limited')
        yield 'C'

    handlers = {
        'openai:gpt-5': stream_a,
        'anthropic:claude-opus-4-6': stream_b,
        'anthropic:claude-sonnet-4-6': stream_c,
    }
    shell = create_shell(
        create_stock_agent(TestModel()),
        deps=None,
        plugins=(),
        usage_limits=None,
        console=Console(file=StringIO()),
        settings=Settings(model='chain:pair'),
        store=store,
        builtin_plugins=(),
        project=ProjectSettings(),
        headless=True,
    )
    shell.session.resolve_model = lambda name: FunctionModel(stream_function=handlers[name], model_name=name)
    try:
        assert shell.session.model == 'chain:pair' and shell.session.model_chosen
        shell.show_model()
        fail_a['on'] = False
        first = await shell.run_turn(TurnStart(text='initial'))
        assert first.outcome == 'completed', first.error
        assert attempts == ['openai:gpt-5']
        # Override chain shares A with the session chain; A failing must fall back to C only.
        fail_a['on'] = True
        attempts.clear()
        ended = await shell.run_turn(TurnStart(text='$chain:other override turn'))
        assert ended.outcome == 'completed', ended.error
        assert attempts == ['openai:gpt-5', 'anthropic:claude-sonnet-4-6']
        assert shell.session.model == 'chain:pair'
        # Every override member failing ends the turn: the bound session fallback must not leak B in,
        # even though its step verdict was cached when the run walked A.
        fail_c['on'] = True
        attempts.clear()
        exhausted = await shell.run_turn(TurnStart(text='$chain:other all fail'))
        assert exhausted.outcome == 'failed', exhausted
        assert attempts == ['openai:gpt-5', 'anthropic:claude-sonnet-4-6']
        # Plain turns still use the bound session fallback (A failing falls back to B).
        attempts.clear()
        plain = await shell.run_turn(TurnStart(text='plain turn'))
        assert plain.outcome == 'completed', plain.error
        assert attempts == ['openai:gpt-5', 'anthropic:claude-opus-4-6']
    finally:
        await shell.close('exit')


async def test_delegated_task_in_override_turn_keeps_session_selection_fallback() -> None:
    # A one-model override naming a selection model: the parent step stays on that model (no fallback onto
    # the rest of the selection), but a task it delegates inherits the model under a child id, where the
    # override no longer marks the run, so the task keeps the selection's fallback.
    attempts: list[tuple[str, str]] = []

    async def stream_first(messages: list[ModelMessage], info: AgentInfo) -> AsyncIterator[str]:
        attempts.append(('first', _last_prompt_text(messages)))
        yield 'first done'

    async def stream_second(messages: list[ModelMessage], info: AgentInfo) -> AsyncIterator[str | DeltaToolCalls]:
        prompt = _last_prompt_text(messages)
        attempts.append(('second', prompt))
        if 'child task' in prompt:
            raise ModelHTTPError(status_code=503, model_name='b:second', body='down')
        if any(isinstance(part, ToolReturnPart) for part in messages[-1].parts):
            yield 'parent done'
        else:
            yield {
                0: DeltaToolCall(
                    name='delegate_task',
                    json_args='{"agent_name": "self", "task": "child task"}',
                    tool_call_id='delegate',
                )
            }

    handlers = {'a:first': stream_first, 'b:second': stream_second}
    session = Session(create_stock_agent(TestModel()), deps=None)
    session.resolve_model = lambda name: FunctionModel(stream_function=handlers[name], model_name=name)
    session.expand_model = lambda name: ['a:first', 'b:second'] if name == 'chain:pair' else [name]
    session.model = 'chain:pair'
    session.plugins = (SubAgents[None](include_self=True, agent_folders=None, task_control=TaskControl()),)
    async with DelegationTasks().opened() as session.delegations:
        result = await session.prompt('delegate please', model='b:second')
    assert result.output == 'parent done', result.output
    assert attempts == [
        ('second', 'delegate please'),
        ('second', 'child task'),
        ('first', 'child task'),
        ('second', 'delegate please'),
    ]
    (record,) = session.delegations.records.values()
    assert record.outcome == 'ok' and record.output == 'first done'
    await session.close_models()


async def test_override_turn_refused_for_sandbox_group_workspace(tmp_path: Path) -> None:
    # A sole group plugin that supplies the workspace itself (#16708): composing runs Pax's
    # `SessionModels`/`SelectionFallback` beside it would make core flatten the group and drop its
    # `get_workspace` override, so the override turn is refused before anything runs or is saved.
    # Keeping the group intact is core's job (#16708); a plain turn is unaffected.
    sandbox = tmp_path / 'sandbox'
    sandbox.mkdir()

    class Probe(AbstractCapability[None]):
        async def before_run(self, ctx: RunContext[None]) -> None:  # pragma: no cover
            raise AssertionError('probe must not run')  # pragma: no cover

    class SandboxGroup(CombinedCapability[None]):
        def get_workspace(self, ctx: RunContext[None], *, ref: object) -> LocalWorkspaceBackend:  # pragma: no cover
            return LocalWorkspaceBackend(sandbox)  # pragma: no cover

    session = Session(
        Agent(TestModel(custom_output_text='answer'), deps_type=type(None)),
        deps=None,
        workspace=tmp_path,
        plugins=[SandboxGroup([Probe()])],
    )
    session.resolve_model = lambda name: TestModel(custom_output_text='answer')
    with pytest.raises(UserError, match="aren't available with this agent"):
        await session.prompt('go', model='openai:gpt-5')
    assert session.messages == []


async def test_second_prompt_during_running_turn_leaves_it_intact(tmp_path: Path) -> None:
    # No VCR test applies: the fakes fail/complete before any request leaves the process.
    # A second `prompt()` during a running turn raises without touching the running turn's models,
    # and the running turn still completes on its resolved model.
    started = anyio.Event()
    release = anyio.Event()

    async def slow_stream(messages: Sequence[ModelMessage], info: AgentInfo) -> AsyncIterator[str]:
        started.set()
        await release.wait()
        yield 'done'

    running_model = _TrackedFunctionModel(slow_stream, model_name='test')
    session = Session(
        Agent(TestModel(custom_output_text='unused'), deps_type=type(None)), deps=None, workspace=tmp_path
    )
    session.resolve_model = lambda name: running_model
    session.model = 'test'
    async with anyio.create_task_group() as tg:

        async def run_first() -> None:
            await session.prompt('first')

        tg.start_soon(run_first)
        await started.wait()
        with pytest.raises(RuntimeError, match='one prompt at a time'):
            await session.prompt('second', model='other')
        assert running_model.enters == 1 and running_model.exits == 0
        release.set()
    assert running_model.exits == 1


async def test_inline_model_without_credentials_fails_turn_instead_of_staying_text(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # `$anthropic:...` with no key: the word clearly parses as a known provider's model and was meant
    # as an override, so the turn fails with the build error instead of quietly running the session
    # model. `$foo:bar` (unknown provider) still stays text. The recording shell's resolver builds
    # nothing (empty `known` map), so the core probe for a known provider runs and fails on its key,
    # while the session model itself stays a fake recording model.
    monkeypatch.delenv('ANTHROPIC_API_KEY', raising=False)
    shell, _buf, calls, _ = _recording_shell(tmp_path, session_model='openai:gpt-5', known={})
    # `_recording_shell`'s session model is a fake, but an empty `known` map starves it too; map the
    # session model back to a fake so only the override word takes the real probe path.
    shell.session.resolve_model = lambda name: (
        calls.append(('openai:gpt-5', name, None)) or _TrackedFunctionModel(_noop_stream, model_name='openai:gpt-5')
        if name == 'openai:gpt-5'
        else name
    )
    try:
        ended = await shell.run_turn(TurnStart(text='$anthropic:claude-opus-4-6 review this'))
        assert ended.outcome == 'failed', ended.error
        assert isinstance(ended.error, ModelBuildError)
        assert calls == []
        plain = await shell.run_turn(TurnStart(text='Show $foo:bar and $USD:50 here'))
        assert plain.outcome == 'completed', plain.error
    finally:
        await shell.close('exit')


async def test_resolver_failure_outside_user_error_fails_turn_for_both_kinds(tmp_path: Path) -> None:
    # No VCR test applies: the resolver fails before any request is made.
    # `parse_prompt_overrides` resolves models before the turn starts, so a resolver failure that is
    # not a `UserError`/`ValueError`/`ImportError` (`RuntimeError`, `KeyError`, ...) must still come
    # back as a failed `TurnEnd` on both paths, not raise past `run_turn`; nothing is saved.
    shell, _buf, calls, _built = _recording_shell(tmp_path, session_model='openai:gpt-5')
    builtin = shell.session.resolve_model

    async def exploding(name: str) -> Model | str:
        if name == 'anthropic:claude-opus-4-6':
            raise RuntimeError('plugin resolver boom')
        resolved = builtin(name)  # pragma: no cover
        return await resolved if isinstance(resolved, Awaitable) else resolved  # pragma: no cover

    shell.session.resolve_model = exploding
    try:
        interactive = await shell.run_turn(TurnStart(text='$anthropic:claude-opus-4-6 review this'))
        assert interactive.outcome == 'failed', interactive.error
        assert isinstance(interactive.error, RuntimeError), interactive.error
        headless_end = await shell.run_turn(TurnStart(text='$anthropic:claude-opus-4-6 review this'), headless=True)
        assert headless_end.outcome == 'failed', headless_end.error
        assert isinstance(headless_end.error, RuntimeError), headless_end.error
        assert calls == []
        assert shell.context.store.model_settings('anthropic:claude-opus-4-6') == {}
    finally:
        await shell.close('exit')


async def test_expand_failure_for_known_provider_raises_model_build_error(tmp_path: Path) -> None:
    # No VCR test applies: these guards fail before any request is made.
    # `expand_model` raising `UserError` for a known provider surfaces as ModelBuildError (want of
    # credentials/account), not a quiet miss; a `ValueError` stays a miss.
    async def expand_raises(name: str) -> list[str]:
        raise UserError('missing credentials')

    async def expand_value_error(name: str) -> list[str]:
        raise ValueError('cannot expand')

    with pytest.raises(ModelBuildError, match='missing credentials'):
        await parse_prompt_overrides(
            '$openai:gpt-5 hi',
            session_model='test',
            expand_model=expand_raises,
            resolve_model=lambda name: name,
            settings_model=lambda name: name,
        )
    missed = await parse_prompt_overrides(
        '$openai:gpt-5 hi',
        session_model='test',
        expand_model=expand_value_error,
        resolve_model=lambda name: name,
        settings_model=lambda name: name,
    )
    assert missed.model is None and missed.text == '$openai:gpt-5 hi'


async def test_probe_member_build_failures_raise_model_build_error(monkeypatch: pytest.MonkeyPatch) -> None:
    # No VCR test applies: these guards fail before any request is made.
    # A resolver `UserError` on a known provider, and a core-probe `UserError` after a `None` build,
    # both surface as ModelBuildError; an unknown provider's resolver error stays a miss.
    async def resolve_user_error(name: str) -> Model | str:
        raise UserError('signed out')

    with pytest.raises(ModelBuildError, match='signed out'):
        await parse_prompt_overrides(
            '$openai:gpt-5 hi',
            session_model='test',
            expand_model=lambda name: [name],
            resolve_model=resolve_user_error,
            settings_model=lambda name: name,
        )
    # Resolver returns the name unchanged (`None` build in `resolve_model_name`): core must infer it.
    # Without a key the core probe raises ModelBuildError; with (a dummy) key it builds. Pin both.
    monkeypatch.delenv('OPENAI_API_KEY', raising=False)
    with pytest.raises(ModelBuildError):
        await parse_prompt_overrides(
            '$openai:gpt-5 hi',
            session_model='test',
            expand_model=lambda name: [name],
            resolve_model=lambda name: name,
            settings_model=lambda name: name,
        )
    monkeypatch.setenv('OPENAI_API_KEY', 'sk-test-dummy')
    probed = await parse_prompt_overrides(
        '$openai:gpt-5 hi',
        session_model='test',
        expand_model=lambda name: [name],
        resolve_model=lambda name: name,
        settings_model=lambda name: name,
    )
    assert probed.model == 'openai:gpt-5'
    missed = await parse_prompt_overrides(
        '$foo:bar hi',
        session_model='test',
        expand_model=lambda name: [name],
        resolve_model=resolve_user_error,
        settings_model=lambda name: name,
    )
    assert missed.model is None and missed.text == '$foo:bar hi'


async def test_try_resolve_unknown_member_build_failure_raises(tmp_path: Path) -> None:
    # No VCR test applies: these guards fail before any request is made.
    # `_try_resolve_model`'s `UserError` guard: a member build failure on a known-provider candidate
    # surfaces as ModelBuildError; on an unknown provider it is a miss. The candidate's own provider
    # is consulted, so an unknown member of a known candidate still raises.
    async def resolve_unknown_member(name: str) -> Model | str:
        raise UserError('unknown model')

    with pytest.raises(ModelBuildError, match='unknown model'):
        await parse_prompt_overrides(
            '$openai:gpt-5 hi',
            session_model='test',
            expand_model=lambda name: ['unknown:bad'],
            resolve_model=resolve_unknown_member,
            settings_model=lambda name: name,
        )
    missed = await parse_prompt_overrides(
        '$foo:bar hi',
        session_model='test',
        expand_model=lambda name: ['unknown:bad'],
        resolve_model=resolve_unknown_member,
        settings_model=lambda name: name,
    )
    assert missed.model is None and missed.text == '$foo:bar hi'


async def test_model_effort_word_misses_when_model_unresolvable() -> None:
    # No VCR test applies: this guard fails before any request is made.
    # A `$MODEL+EFFORT` word whose model part does not resolve (its expanded members do not
    # build) is a miss, not an override: the word stays text, even when the effort is valid
    # for the model the settings lookup names.
    missed = await parse_prompt_overrides(
        '$foo:bar+low hi',
        session_model='test',
        expand_model=lambda name: ['foo:bad'],
        resolve_model=lambda name: name,
        settings_model=lambda name: 'openai:gpt-5' if name == 'foo:bar' else name,
    )
    assert missed.model is None and missed.effort is None and missed.text == '$foo:bar+low hi'


async def test_mask_code_spans_leaves_unclosed_inline_run_live() -> None:
    # No VCR test applies: masking decides whether a word is an override before any request.
    # The override word sits at a whitespace edge, so only masking decides its fate: an unclosed
    # run blanks nothing and the word resolves; a closed span blanks it and the word stays text.
    async def expand(name: str) -> list[str]:
        return [name]

    def resolve(name: str) -> Model:
        return FunctionModel(lambda req, info: ModelResponse(parts=[TextPart('ok')]), model_name=name)

    def identity(name: str) -> str:
        return name

    unclosed = await parse_prompt_overrides(
        '` $openai:gpt-5 explain',
        session_model='test',
        expand_model=expand,
        resolve_model=resolve,
        settings_model=identity,
    )
    assert unclosed.model == 'openai:gpt-5'
    closed = await parse_prompt_overrides(
        'a ` $openai:gpt-5 ` b',
        session_model='test',
        expand_model=expand,
        resolve_model=resolve,
        settings_model=identity,
    )
    assert closed.model is None and closed.text == 'a ` $openai:gpt-5 ` b'
    fenced = await parse_prompt_overrides(
        '` $openai:gpt-5\ncode\n` done',
        session_model='test',
        expand_model=expand,
        resolve_model=resolve,
        settings_model=identity,
    )
    # A run opened on one line and closed on another masks per line, so neither line blanks:
    # the word on the first line sits at a whitespace edge and resolves.
    assert fenced.model == 'openai:gpt-5'


class _SettingsCapturingRun(AbstractCapability[None]):
    """Records the settings each model request would send with."""

    def __init__(self) -> None:
        self.seen_settings: list[ModelSettings | None] = []

    async def before_model_request(
        self, ctx: RunContext[None], request_context: ModelRequestContext
    ) -> ModelRequestContext:
        self.seen_settings.append(request_context.model_settings)
        return request_context


class _SettingsCapturingCompaction(AbstractCapability[None]):
    """Records the settings the compaction run would send with, and yields a one-request summary history."""

    def __init__(self) -> None:
        self.seen_settings: list[ModelSettings | None] = []

    async def compact_history(self, ctx: RunContext[None], request: CompactionRequest) -> CompactionResult | None:
        self.seen_settings.append(request.conversation_request.settings)
        part = CompactionPart(content='summary')
        return CompactionResult(messages=[ModelRequest(parts=[part])], part=part, handler='capture')


class _MergedSettingsCapture(AbstractCapability[None]):
    """Records the settings merged for each model request, as the model receives them."""

    def __init__(self) -> None:
        self.seen_settings: list[ModelSettings | RealtimeModelSettings] = []

    def get_model_settings(self) -> Callable[[RunContext[None]], ModelSettings]:
        def resolve(ctx: RunContext[None]) -> ModelSettings:
            settings = ctx.model_settings or ModelSettings()
            self.seen_settings.append(settings)
            return ModelSettings()

        return resolve


async def test_failed_turn_settles_models_exactly_once(tmp_path: Path) -> None:
    # A failed turn's teardown runs once: the tracked model's exit count is one per settle-close,
    # so a second settle would retire (and close) the same stack twice.
    async def fail(messages: Sequence[ModelMessage], info: AgentInfo) -> AsyncIterator[str]:
        raise RuntimeError('boom')
        yield ''  # pragma: no cover

    tracked = _TrackedFunctionModel(fail, model_name='a:first')
    session = Session(
        create_stock_agent(TestModel(custom_output_text='unused')),
        deps=None,
        workspace=tmp_path,
        plugins=[_SettingsCapturingRun()],
    )
    session.model = 'a:first'
    session.resolve_model = lambda name: tracked
    try:
        with pytest.raises(RuntimeError, match='boom'):
            await session.prompt('failing turn')
        assert tracked.exits == 1
    finally:
        await session.close_models()


async def test_override_turn_does_not_forward_session_model_auth_headers(tmp_path: Path) -> None:
    # `prompt(model=...)` without its own settings must not reuse the session model's settings
    # scoped to the replacement model: a gateway credential in `extra_headers` saved for the
    # session model would otherwise go to another provider.
    capture = _SettingsCapturingRun()
    session = Session(
        create_stock_agent(TestModel(custom_output_text='unused')),
        deps=None,
        workspace=tmp_path,
        plugins=[capture],
    )
    session.model = 'a:first'
    session.model_settings = ModelSettings(extra_headers={'Authorization': 'Bearer session-secret'})
    session.resolve_model = lambda name: _TrackedFunctionModel(_noop_stream, model_name=name)
    try:
        await session.prompt('plain turn')
        assert any(
            (seen or ModelSettings()).get('extra_headers') == {'Authorization': 'Bearer session-secret'}
            for seen in capture.seen_settings
        )
        capture.seen_settings.clear()
        await session.prompt('override turn', model='other')
        assert capture.seen_settings and all(
            'extra_headers' not in (seen or ModelSettings()) for seen in capture.seen_settings
        )
    finally:
        await session.close_models()


async def test_task_prompt_bind_during_override_turn_keeps_session_defaults(tmp_path: Path) -> None:
    # No VCR test applies: the fakes answer locally; the claim is which settings each run sends with.
    # A task prompt resumed beside an override turn runs on the session model with its family defaults,
    # while the override turn's own run sends none of the session model's defaults.
    capture = _MergedSettingsCapture()
    started = anyio.Event()
    release = anyio.Event()

    async def slow_stream(messages: Sequence[ModelMessage], info: AgentInfo) -> AsyncIterator[str]:
        started.set()
        await release.wait()
        yield 'done'

    handlers: dict[str, StreamFunctionDef] = {'b:second': slow_stream, 'a:first': _noop_stream}

    session = Session(
        create_stock_agent(TestModel(custom_output_text='unused')),
        deps=None,
        workspace=tmp_path,
        plugins=[capture, SubAgents[None](include_self=True, agent_folders=None, task_control=TaskControl())],
    )
    session.resolve_model = lambda name: _TrackedFunctionModel(handlers[name], model_name=name)
    session.model = 'a:first'
    session.model_defaults = lambda name: ModelSettings(temperature=0.7) if name == 'a:first' else None
    task_settings: list[ModelSettings | RealtimeModelSettings] = []
    override_settings: list[ModelSettings | RealtimeModelSettings] = []
    async with DelegationTasks().opened() as session.delegations:
        record = DelegationTask(
            id='task', agent_name='self', prompt='hello', conversation_id=session.summary.id, status='finished'
        )
        session.delegations.records[record.id] = record
        async with anyio.create_task_group() as tg:

            async def run_turn() -> None:
                await session.prompt('first', model='b:second')

            tg.start_soon(run_turn)
            await started.wait()
            override_settings = list(capture.seen_settings)
            capture.seen_settings.clear()
            await session.prompt_task(agent_name=record.agent_name, task_id=record.id, text='resume')
            task_settings = list(capture.seen_settings)
            release.set()
    assert task_settings and any(seen.get('temperature') == 0.7 for seen in task_settings), task_settings
    # The resumed child's own request runs inside the delegate call, not as a session turn, so it
    # carries no defaults; the task-prompt run's requests on either side of it do.
    assert task_settings[1].get('temperature') != 0.7, task_settings
    assert task_settings[-1].get('temperature') == 0.7, task_settings
    # The override turn's own request merged before it blocked, and carries none of the session defaults.
    assert override_settings and all(seen.get('temperature') != 0.7 for seen in override_settings), override_settings
    await session.close_models()


async def test_compact_after_refused_override_keeps_session_settings(tmp_path: Path) -> None:
    # No VCR test applies: the fakes answer locally; the claim is which settings compaction sends with.
    # A refused override turn (the group gate raises before any turn runs) must leave nothing behind:
    # a `/compact` right after it still carries the session model's `model_settings`.
    sandbox = tmp_path / 'sandbox'
    sandbox.mkdir()

    class SandboxGroup(CombinedCapability[None]):
        def get_workspace(self, ctx: RunContext[None], *, ref: object) -> LocalWorkspaceBackend:  # pragma: no cover
            return LocalWorkspaceBackend(sandbox)  # pragma: no cover

    capture = _SettingsCapturingCompaction()
    session = Session(
        Agent(TestModel(custom_output_text='answer'), deps_type=type(None)),
        deps=None,
        workspace=tmp_path,
        plugins=[SandboxGroup([AbstractCapability[None]()])],
    )
    session.resolve_model = lambda name: TestModel(custom_output_text='answer')
    session.model = 'openai:gpt-5'
    session.model_settings = ModelSettings(max_tokens=9)
    await session.prompt('seed the history')
    with pytest.raises(UserError, match="aren't available with this agent"):
        await session.prompt('go', model='openai:gpt-5')
    result = await session.compact_history(capabilities=[capture])
    assert result.compactions, result
    assert capture.seen_settings and capture.seen_settings[0] is not None
    assert (capture.seen_settings[0] or {}).get('max_tokens') == 9


async def test_override_turn_runs_beside_bare_combined_capability(tmp_path: Path) -> None:
    # No VCR test applies: the fakes answer locally; the claim is that the turn runs at all.
    # A sole bare `CombinedCapability` (the class itself, not a subclass) is not a group core
    # would flatten, so an override turn beside it runs instead of being refused.
    session = Session(
        Agent(TestModel(custom_output_text='answer'), deps_type=type(None)),
        deps=None,
        workspace=tmp_path,
        plugins=[CombinedCapability([AbstractCapability[None]()])],
    )
    session.resolve_model = lambda name: TestModel(custom_output_text='answer')
    try:
        result = await session.prompt('go', model='openai:gpt-5')
    finally:
        await session.close_models()
    assert result.output == 'answer'


async def test_override_turn_sends_own_settings_without_saved_base(tmp_path: Path) -> None:
    # No VCR test applies: the fakes answer locally; the claim is which settings the request sends.
    # An override turn carrying its own `model_settings` with no saved base for the target model
    # (`saved_model_settings` unwired here) sends exactly its own settings: none of the session
    # model's saved fields ride along.
    capture = _SettingsCapturingRun()
    session = Session(
        create_stock_agent(TestModel(custom_output_text='unused')),
        deps=None,
        workspace=tmp_path,
        plugins=[capture],
    )
    session.model = 'a:first'
    session.model_settings = ModelSettings(extra_headers={'Authorization': 'Bearer session-secret'})
    session.resolve_model = lambda name: _TrackedFunctionModel(_noop_stream, model_name=name)
    try:
        await session.prompt('override turn', model='other', model_settings=ModelSettings(max_tokens=7))
    finally:
        await session.close_models()
    assert capture.seen_settings and all(
        (seen or ModelSettings()).get('max_tokens') == 7 for seen in capture.seen_settings
    ), capture.seen_settings
    assert all('extra_headers' not in (seen or ModelSettings()) for seen in capture.seen_settings)


async def test_shell_override_turn_runs_beside_a_sole_supplied_group(tmp_path: Path) -> None:
    # No VCR test applies: the fakes answer locally; the claim is which model the run sends with.
    # The shell's run plugins append UI hooks beside whatever was supplied, so the run core binds
    # never has the supplied group as its only capability: the override turn runs on the override
    # model instead of being refused. The embedder gate (`test_override_turn_refused_for_sandbox_
    # group_workspace`) still refuses `Session.prompt` beside a sole group.
    sandbox = tmp_path / 'sandbox'
    sandbox.mkdir()

    class SandboxGroup(CombinedCapability[None]):
        def get_workspace(self, ctx: RunContext[None], *, ref: object) -> LocalWorkspaceBackend:  # pragma: no cover
            return LocalWorkspaceBackend(sandbox)  # pragma: no cover

    calls: list[tuple[str, str]] = []

    def respond_for(label: str) -> StreamFunctionDef:
        async def respond(messages: list[ModelMessage], info: AgentInfo) -> AsyncIterator[str]:
            calls.append((label, _last_prompt_text(messages)))
            yield 'answer'

        return respond

    buf = StringIO()
    shell = create_shell(
        Agent(_TrackedFunctionModel(respond_for('agent-own'), model_name='agent-own')),
        deps=None,
        plugins=[SandboxGroup([AbstractCapability[None]()])],
        usage_limits=None,
        console=Console(file=buf),
        settings=Settings(model='openai:gpt-5'),
        store=SettingsStore(tmp_path / 'config.db'),
        builtin_plugins=(),
        project=ProjectSettings(),
        headless=True,
    )
    shell.session.resolve_model = lambda name: _TrackedFunctionModel(respond_for(name), model_name=name)
    try:
        ended = await shell.run_turn(TurnStart(text='$anthropic:claude-opus-4-6 hello'))
    finally:
        await shell.close('exit')
    assert ended.outcome == 'completed'
    assert calls == [('anthropic:claude-opus-4-6', 'hello')]


async def test_prompt_model_arg_never_gets_session_model_settings(tmp_path: Path) -> None:
    # No VCR test applies: the fakes answer locally; the claim is which settings the run sends with.
    # An embedder's `prompt(model=other)` must not receive the session model's
    # settings, while a plain `prompt` on the session model still does.
    capture = _SettingsCapturingRun()
    session = Session(
        Agent(TestModel(custom_output_text='answer'), deps_type=type(None)),
        deps=None,
        workspace=tmp_path,
        plugins=[capture],
    )
    session.model_settings = ModelSettings(max_tokens=7, temperature=0.2)
    session.model = 'openai:gpt-5'
    session.resolve_model = lambda name: TestModel(custom_output_text='answer')
    await session.prompt('hi', model='anthropic:claude-opus-4-6')
    assert capture.seen_settings and all(
        seen is None or ('max_tokens' not in seen and 'temperature' not in seen) for seen in capture.seen_settings
    ), capture.seen_settings
    await session.prompt('again')
    assert any(seen and seen.get('max_tokens') == 7 for seen in capture.seen_settings), capture.seen_settings


async def test_first_turn_override_syncs_session_settings_for_compaction(tmp_path: Path) -> None:
    """An override first turn leaves the session model's saved settings loaded, so compaction carries them."""
    store = SettingsStore(tmp_path / 'config.db')
    store.save_model_settings('openai:gpt-5', {'openai_reasoning_effort': 'low', 'max_tokens': 123})
    shell, _, calls, _ = _recording_shell(tmp_path, session_model='openai:gpt-5', store=store)
    try:
        ended = await shell.run_turn(TurnStart(text='$anthropic:claude-opus-4-6 explain closures'))
        assert ended.outcome == 'completed', ended.error
        assert calls[0][0] == 'anthropic:claude-opus-4-6'
        # Session state now carries the session model's saved settings, not the override's.
        saved = store.model_settings('openai:gpt-5')
        assert saved.get('openai_reasoning_effort') == 'low'
        assert saved.get('max_tokens') == 123
        capture = _SettingsCapturingCompaction()
        result = await shell.session.compact_history(capabilities=[capture])
        assert result.compactions, result
        # The compaction request the run built carries the session model's saved settings.
        assert capture.seen_settings and capture.seen_settings[0] is not None
        seen = capture.seen_settings[0] or {}
        assert seen.get('openai_reasoning_effort') == 'low'
        assert seen.get('max_tokens') == 123
    finally:
        await shell.close('exit')


_ASTRA = 'openai:gpt-6.3-astra'
_PERSISTENT_NOTICE = 'Persistent reasoning is on for GPT-6.3 Astra. Turn it off in /model settings.'


async def test_inline_effort_turns_persistent_reasoning_off_for_one_turn(tmp_path: Path) -> None:
    """`+EFFORT` replaces the deadline for its turn, so core never gets both; the next turn has it again.

    Not a VCR test: the settings are recorded before any request.
    """
    shell, buf, calls, _ = _recording_shell(tmp_path, session_model=_ASTRA, known={_ASTRA: _ASTRA})
    try:
        assert (await shell.run_turn(TurnStart(text='think hard +high'))).outcome == 'completed'
        assert _PERSISTENT_NOTICE not in buf.getvalue()
        settings = calls[-1][2] or {}
        assert settings.get('openai_reasoning_effort') == 'high'
        assert settings.get('openai_reasoning_deadline') is None
        assert (await shell.run_turn(TurnStart(text='next'))).outcome == 'completed'
        settings = calls[-1][2] or {}
        assert settings.get('openai_reasoning_deadline') == '24h'
        assert 'openai_reasoning_effort' not in settings
    finally:
        await shell.close('exit')


async def test_inline_effort_wins_over_saved_persistent_reasoning(tmp_path: Path) -> None:
    """A saved row turns persistent reasoning on like the default, and `+EFFORT` still replaces it for its turn.

    Not a VCR test: the settings are recorded before any request.
    """
    store = SettingsStore(tmp_path / 'config.db')
    store.save_model_settings(_ASTRA, {'openai_persistent_reasoning': True})
    shell, _, calls, _ = _recording_shell(tmp_path, session_model=_ASTRA, known={_ASTRA: _ASTRA}, store=store)
    try:
        assert (await shell.run_turn(TurnStart(text='think hard +high'))).outcome == 'completed'
        settings = calls[-1][2] or {}
        assert settings.get('openai_reasoning_effort') == 'high'
        assert settings.get('openai_reasoning_deadline') is None
    finally:
        await shell.close('exit')


@pytest.mark.parametrize(
    'own', [ModelSettings(thinking='high'), OpenAIResponsesModelSettings(openai_reasoning_effort='low')]
)
async def test_no_persistent_reasoning_notice_when_a_supplied_agent_sets_reasoning(
    tmp_path: Path, own: ModelSettings
) -> None:
    """The agent's own setting replaces the deadline, so the notice would be wrong, and isn't spent.

    Not a VCR test: the notice would print before any request.
    """
    store = SettingsStore(tmp_path / 'config.db')
    shell, buf, _, _ = _recording_shell(tmp_path, session_model=_ASTRA, known={_ASTRA: _ASTRA}, store=store)
    try:
        assert isinstance(shell.agent, Agent)
        shell.agent.model_settings = own
        assert (await shell.run_turn(TurnStart(text='hello'))).outcome == 'completed'
        assert _PERSISTENT_NOTICE not in buf.getvalue()
        assert store.first_notice('persistent-reasoning')
    finally:
        await shell.close('exit')


async def test_persistent_reasoning_notice_shows_once_per_user(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Shown on the first turn on GPT-6.3 Astra with it on, then never again, even after a restart.

    Not a VCR test: the notice prints before any request.
    """
    store = SettingsStore(tmp_path / 'config.db')
    known = {'openai:gpt-5': 'openai:gpt-5', _ASTRA: _ASTRA}
    shell, buf, _, _ = _recording_shell(tmp_path, session_model='openai:gpt-5', known=known, store=store)
    try:
        assert (await shell.run_turn(TurnStart(text='hello'))).outcome == 'completed'
        assert _PERSISTENT_NOTICE not in buf.getvalue()
        assert (await shell.run_turn(TurnStart(text=f'${_ASTRA} hello'))).outcome == 'completed'
        writes: list[str] = []
        monkeypatch.setattr(store, 'first_notice', writes.append)
        assert (await shell.run_turn(TurnStart(text=f'${_ASTRA} again'))).outcome == 'completed'
        assert buf.getvalue().count(_PERSISTENT_NOTICE) == 1
        assert writes == []
        monkeypatch.undo()
    finally:
        await shell.close('exit')
    shell, buf, _, _ = _recording_shell(tmp_path, session_model=_ASTRA, known={_ASTRA: _ASTRA}, store=store)
    try:
        assert (await shell.run_turn(TurnStart(text='hello'))).outcome == 'completed'
        assert _PERSISTENT_NOTICE not in buf.getvalue()
    finally:
        await shell.close('exit')


async def test_no_persistent_reasoning_notice_when_off(tmp_path: Path) -> None:
    """Not a VCR test: the notice would print before any request."""
    store = SettingsStore(tmp_path / 'config.db')
    store.save_model_settings(_ASTRA, {'openai_persistent_reasoning': False})
    shell, buf, calls, _ = _recording_shell(tmp_path, session_model=_ASTRA, known={_ASTRA: _ASTRA}, store=store)
    try:
        assert (await shell.run_turn(TurnStart(text='hello'))).outcome == 'completed'
        assert _PERSISTENT_NOTICE not in buf.getvalue()
        assert (calls[-1][2] or {}).get('openai_reasoning_effort') == 'medium'
    finally:
        await shell.close('exit')
