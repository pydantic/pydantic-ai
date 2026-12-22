"""What two of a harness capability on one agent mean.

Every capability this package ships has a case in `tests/harness/capability_cases.py` whose `combine`
says what two of it mean, and `test_every_capability_has_a_case` fails when one is missing. That module
describes the answers and what picks between them; this one checks that each holds.

The core half of this lives in `pydantic-ai`'s `tests/test_capability_combine.py`.

One of the names imported below is private to pydantic-ai, which is right: the duplicate-resolution
pipeline is internal and no code in this package needs it. This file reaches in anyway rather than
reimplementing it -- a lookalike would drift from the real answer silently, which is the one thing the
policy table exists to prevent. Whether a class declares a default `id` matching its policy is the
`default_id_matches_combine` contract, in `test_capability_contracts.py`. Both packages change in the
same pull request, so a rename fails this file alongside the change that made it.
"""

from __future__ import annotations

import importlib
from collections import Counter
from collections.abc import AsyncIterator, Callable
from importlib.util import find_spec
from pathlib import Path
from typing import Any

import pytest

from pydantic_ai import Agent
from pydantic_ai.capabilities import CombinedCapability, Thinking
from pydantic_ai.capabilities.abstract import (
    _combine_duplicate_capabilities as combine_duplicate_capabilities,  # pyright: ignore[reportPrivateUsage]
    leaf_capabilities,
)
from pydantic_ai.exceptions import UserError
from pydantic_ai.messages import ModelMessage, ToolReturnPart
from pydantic_ai.models.function import AgentInfo, DeltaToolCall, DeltaToolCalls, FunctionModel
from pydantic_ai.models.test import TestModel
from pydantic_ai.workspaces import LocalWorkspaceBackend
from pydantic_ai_harness import (
    CodeMode,
    Coder,
    DenyUnanswered,
    RepairToolArguments,
    RepoContext,
    Researcher,
    RestateChangedInstructions,
    SubAgent,
    SubAgents,
    SummarizingCompaction,
    SystemReminders,
)
from pydantic_ai_harness.sub_agents import AgentOverride
from pydantic_ai_harness.system_reminders import LLMReminder

from ..capability_cases import Anonymous, Collides, Narrows, Rejected, shipped_capability_types
from .capability_cases import CASES, COMBINE_ROOT_A, HARNESS_CAPABILITY_PACKAGES


def test_the_capability_walk_hides_a_missing_extra_and_nothing_else(monkeypatch: pytest.MonkeyPatch) -> None:
    """The walk may ignore an uninstalled optional group, and must not ignore anything else.

    Both halves have been wrong. Catching every exception let `AWSLambdaDurability` vanish from the
    discovered set, so the exhaustiveness check passed against a set that could not contain the
    capability it existed to catch. Catching only `ModuleNotFoundError` then broke every slim lane,
    because a module guarding its optional dependency re-raises install guidance as a plain
    `ImportError`. `ImportError` covers both, and stops there.
    """
    real_import = importlib.import_module

    def raise_for(target: str, exc: Exception) -> Callable[..., Any]:
        def fake(name: str, *args: Any, **kwargs: Any) -> Any:
            if name == target:
                raise exc
            return real_import(name, *args, **kwargs)

        return fake

    # Any module the walk visits will do; the class it defines is re-exported elsewhere, so what
    # is under test is that the *import failure* is recorded as skipped rather than propagated.
    a_capability_module = 'pydantic_ai_harness.sub_agents._capability'

    def wrapped_in_user_error() -> Exception:
        """What a capability raises when it builds something needing a missing extra at import.

        Raised and caught rather than constructed, because `__context__` is attached by *raising*
        inside an `except` block -- which is exactly the shape the walk has to recognise.
        """
        try:
            try:
                raise ImportError('No module named markdownify')
            except ImportError:
                raise UserError('WebFetch(local=True) requires the `web-fetch` optional group')
        except UserError as user_error:
            return user_error

    # A missing optional group is skipped, in every shape it reaches the walk in.
    for exc in (
        ModuleNotFoundError('no module'),
        ImportError('Please install the `x` package'),
        wrapped_in_user_error(),
    ):
        monkeypatch.setattr(importlib, 'import_module', raise_for(a_capability_module, exc))
        _, skipped = shipped_capability_types(HARNESS_CAPABILITY_PACKAGES)
        assert a_capability_module in skipped, f'{type(exc).__name__} should be treated as a missing extra'

    # Anything else is a real failure and has to surface rather than shrink the set.
    monkeypatch.setattr(importlib, 'import_module', raise_for(a_capability_module, ValueError('bad constant')))
    with pytest.raises(ValueError, match='bad constant'):
        shipped_capability_types(HARNESS_CAPABILITY_PACKAGES)


@pytest.mark.parametrize('name', sorted(CASES))
def test_capability_combine_policy_holds(name: str) -> None:
    """Each capability composes -- or refuses to -- the way its policy says."""
    policy = CASES[name].combine
    shipped, _ = shipped_capability_types(HARNESS_CAPABILITY_PACKAGES)
    if name not in shipped:  # pragma: lax no cover
        pytest.skip(f'{name} needs an optional dependency group that is not installed')
    capability_type = shipped[name]

    if isinstance(policy, (Anonymous, Collides, Rejected)):
        # Two never meet, as the `default_id_matches_combine` contract checks: there is nothing to combine.
        return

    if isinstance(policy, Narrows):
        first, second = policy.make(capability_type)
        assert first.id is not None and first.id == second.id
        assert capability_type.combine([first, first]) is first
        with pytest.raises(UserError, match='disagree on'):
            capability_type.combine([first, second])
        return
    first, second = policy.make()
    assert first.id is not None and first.id == second.id, (
        f'{name} is declared `Combines` but two instances do not share an id'
    )
    policy.check(type(first).combine([first, second]))


# Asyncio only: `Agent.run` reaches `asyncio.create_task` for its lifecycle hooks.
@pytest.mark.parametrize('anyio_backend', ['asyncio'])
@pytest.mark.parametrize(
    'name', sorted(n for n, c in CASES.items() if isinstance(c.combine, Collides) and c.combine.make is not None)
)
async def test_two_of_a_colliding_capability_still_raise(name: str, anyio_backend: str) -> None:
    """A `Collides` entry states a fact about the capability, so the fact is checked.

    Each pair here is built with *different* configuration -- two roots, two timeouts --
    because that is exactly the shape the reasons in this table used to claim was supported. It is
    not: the toolset's tool names are fixed, so the second registration conflicts with the first.
    """
    shipped, _ = shipped_capability_types(HARNESS_CAPABILITY_PACKAGES)
    if name not in shipped:  # pragma: no cover
        pytest.skip(f'{name} needs an optional dependency group that is not installed')
    policy = CASES[name].combine
    assert isinstance(policy, Collides) and policy.make is not None

    first, second = policy.make(shipped[name])
    agent = Agent(TestModel(), deps_type=type(None), capabilities=[first, second])
    with pytest.raises(UserError, match='conflicts with existing tool'):
        await agent.run('hello', workspace=LocalWorkspaceBackend(COMBINE_ROOT_A))


@pytest.mark.parametrize(
    ('field_name', 'first_kwargs', 'second_kwargs'),
    [
        pytest.param(
            'shared_capabilities', {'shared_capabilities': [Thinking(effort='high')]}, {}, id='shared_capabilities'
        ),
        pytest.param(
            'inherit_tools',
            {'inherit_tools': True},
            {'inherit_tools': False},
            id='inherit_tools',
            marks=pytest.mark.filterwarnings('ignore::pydantic_ai_harness.HarnessDeprecationWarning'),
        ),
        pytest.param('tool_name', {'tool_name': 'delegate_task'}, {'tool_name': 'ask_specialist'}, id='tool_name'),
        pytest.param('forward_usage', {'forward_usage': False}, {'forward_usage': True}, id='forward_usage'),
        pytest.param('max_retries', {'max_retries': 5}, {'max_retries': 2}, id='max_retries'),
        pytest.param('contain_errors', {'contain_errors': True}, {'contain_errors': False}, id='contain_errors'),
        # `None` disables disk loading entirely. The generic merge reads `None` as "not stated" and
        # would take the other value, re-enabling it in *either* order -- so an explicit disable
        # never survived. Composing only the roster is what makes that impossible.
        pytest.param('agent_folders', {'agent_folders': None}, {'agent_folders': 'agents'}, id='agent_folders'),
        pytest.param(
            'agent_overrides',
            {'agent_overrides': {'alpha': AgentOverride(model=TestModel(settings={'temperature': 0.0}))}},
            {'agent_overrides': {'alpha': AgentOverride(model=TestModel(settings={'temperature': 1.0}))}},
            id='agent_overrides_model_settings',
        ),
        pytest.param(
            'shared_capabilities',
            {'shared_capabilities': [SummarizingCompaction(model=TestModel(settings={'temperature': 0.0}))]},
            {'shared_capabilities': [SummarizingCompaction(model=TestModel(settings={'temperature': 1.0}))]},
            id='shared_capabilities_model_settings',
        ),
    ],
)
def test_sub_agents_compose_the_roster_and_nothing_else(
    field_name: str, first_kwargs: dict[str, Any], second_kwargs: dict[str, Any]
) -> None:
    """Only `agents` and `models` merge; every other field has to already agree.

    `SubAgents` has fifteen public fields and all but those two say *how* the delegates run rather
    than who they are, so merging one applies one harness's policy to the other's sub-agents. An
    allow-list is what keeps that true for fields added later: they are refused until someone
    decides, rather than merged by a default nobody chose.
    """
    first = SubAgents[Any](agents=[SubAgent(_child('alpha'), description='alpha')], **first_kwargs)
    second = SubAgents[Any](agents=[SubAgent(_child('beta'), description='beta')], **second_kwargs)

    with pytest.raises(UserError, match=f'disagree on {field_name!r}'):
        SubAgents.combine([first, second])


def test_code_mode_merges_after_a_run_changed_its_stats() -> None:
    """Two identical `CodeMode` still merge once one has been used: its counters are state, not configuration.

    Not a VCR test: `combine` makes no request.
    """
    first, second = CodeMode[Any](), CodeMode[Any]()
    first.speculation_stats.launched += 1

    assert CodeMode.combine([first, second]) is first


def test_system_reminders_keep_two_llm_reminders_whose_models_differ_only_in_settings() -> None:
    """Reminders asking two differently configured models are two reminders, so both keep firing.

    Not a VCR test: `combine` makes no request.
    """
    first = LLMReminder[Any](interval=10, model=TestModel(settings={'temperature': 0.0}))
    second = LLMReminder[Any](interval=10, model=TestModel(settings={'temperature': 1.0}))

    merged = SystemReminders.combine(
        [
            SystemReminders[Any](dynamic_reminders=[first]),
            SystemReminders[Any](dynamic_reminders=[second]),
        ]
    )

    assert isinstance(merged, SystemReminders)
    assert list(merged.dynamic_reminders) == [first, second]


def test_restate_changed_instructions_repeat_every_name_either_lists() -> None:
    """Two lists of names union, in the order they were first named; `None` winning is the case's own check.

    Not a VCR test: `combine` makes no request.
    """
    merged = RestateChangedInstructions[None].combine(
        [
            RestateChangedInstructions[None](names=['plan', 'mode']),
            RestateChangedInstructions[None](names=['mode', 'tone']),
        ]
    )

    assert isinstance(merged, RestateChangedInstructions)
    assert list(merged.names or ()) == ['plan', 'mode', 'tone']


def test_deny_unanswered_keeps_the_later_custom_message_over_a_plain_one() -> None:
    """The later custom text wins, and a later plain `DenyUnanswered()` doesn't put the default text back.

    Not a VCR test: `combine` makes no request.
    """
    merged = DenyUnanswered[None].combine(
        [
            DenyUnanswered[None](message='Nobody approved it.', question_message='Nobody can answer.'),
            DenyUnanswered[None](message='No approver was on duty.'),
            DenyUnanswered[None](),
        ]
    )

    assert isinstance(merged, DenyUnanswered)
    assert (merged.message, merged.question_message) == ('No approver was on duty.', 'Nobody can answer.')


def test_deny_unanswered_keeps_the_default_messages_when_no_instance_changes_them() -> None:
    """Two plain instances combine to one with the default texts.

    Not a VCR test: `combine` makes no request.
    """
    plain = DenyUnanswered[None]()
    merged = DenyUnanswered[None].combine([DenyUnanswered[None](), DenyUnanswered[None]()])

    assert isinstance(merged, DenyUnanswered)
    assert (merged.message, merged.question_message) == (plain.message, plain.question_message)


@pytest.mark.filterwarnings('ignore::pydantic_ai_harness.HarnessDeprecationWarning')
async def test_repo_context_keeps_sniffing_custom_traversal_tools_after_combining(tmp_path: Path) -> None:
    """Custom traversal tool names stated before a plain `RepoContext` still surface a nested file once combined.

    The combined one is a copy of the later, plain instance, whose `__post_init__` decided not to sniff tool calls.
    Not a VCR test: the model is a `FunctionModel` and the tool is local.
    """
    (tmp_path / 'sub').mkdir()
    (tmp_path / 'sub' / 'AGENTS.md').write_text('NESTED BODY')
    surfaced: list[bool] = []

    async def stream(messages: list[ModelMessage], info: AgentInfo) -> AsyncIterator[DeltaToolCalls | str]:
        if not any(isinstance(part, ToolReturnPart) for message in messages for part in message.parts):
            yield {0: DeltaToolCall(name='list_dir', json_args='{"path":"sub"}', tool_call_id='list')}
        else:
            surfaced.append('NESTED BODY' in str(messages))
            yield 'done'

    def list_dir(path: str) -> str:
        return 'AGENTS.md'

    custom = RepoContext[None](autoload_instructions=False, traversal_tool_names=frozenset({'list_dir'}))
    plain = RepoContext[None](autoload_instructions=False)
    agent = Agent(
        FunctionModel(stream_function=stream), deps_type=type(None), capabilities=[custom, plain], tools=[list_dir]
    )
    await agent.run('go', workspace=LocalWorkspaceBackend(working_dir=tmp_path))

    assert surfaced == [True]


def _child(name: str) -> Agent[Any, str]:
    return Agent(TestModel(), name=name)


def test_coder_composes_with_plain_sub_agents() -> None:
    tree = CombinedCapability([Coder[Any](), SubAgents[Any](agents=[SubAgent(_child('worker'))])])
    combined = combine_duplicate_capabilities(tree, [tree.capabilities])
    sub_agents = [leaf for leaf in leaf_capabilities(combined) if isinstance(leaf, SubAgents)]
    assert len(sub_agents) == 1
    assert sub_agents[0].include_self
    assert [entry.agent.name for entry in sub_agents[0].agents] == ['worker']


def test_coder_composes_with_its_own_repo_context_and_repair_tool_arguments() -> None:
    """A `RepoContext` and a `RepairToolArguments` of your own beside `Coder` combine with the ones it bundles.

    Not a VCR test: combining makes no request.
    """
    tree = CombinedCapability([Coder[None](), RepoContext[None](filenames=('CLAUDE.md',)), RepairToolArguments[None]()])
    combined = combine_duplicate_capabilities(tree, [tree.capabilities])
    leaves = leaf_capabilities(combined)
    counts = Counter(type(leaf).__name__ for leaf in leaves)
    assert (counts['RepoContext'], counts['RepairToolArguments']) == (1, 1)
    repo_context = next(leaf for leaf in leaves if isinstance(leaf, RepoContext))
    assert list(repo_context.filenames) == ['AGENTS.md', 'CLAUDE.md']


@pytest.mark.skipif(
    find_spec('ddgs') is None or find_spec('markdownify') is None,
    reason='`Researcher` needs the `researcher` optional group.',
)
async def test_coder_and_researcher_compose() -> None:
    """Coder's private limits coexist with Researcher's independent tools and limits.

    Both harnesses bring a `SubAgents`, so this also covers them merging into one roster: Researcher's
    delegate, plus the running agent that Coder delegates to.
    """
    tree = CombinedCapability([Coder[Any](), Researcher[Any]()])
    combined = combine_duplicate_capabilities(tree, [tree.capabilities])
    leaves = leaf_capabilities(combined)
    counts = Counter(type(leaf).__name__ for leaf in leaves)
    assert counts['ToolOutputLimits'] == 1
    assert counts['_BoundToolOutputs'] == 1
    assert counts['SubAgents'] == 1
    sub_agents = next(leaf for leaf in leaves if isinstance(leaf, SubAgents))
    assert [entry.agent.name for entry in sub_agents.agents] == ['researcher']
    assert sub_agents.include_self
