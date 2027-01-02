"""Tests for the DynamicWorkflow capability."""

from __future__ import annotations

import asyncio
import functools
import importlib.util
import re
from collections.abc import Awaitable, Callable
from dataclasses import replace
from importlib.machinery import ModuleSpec
from typing import Any, TypeVar

import pytest
from inline_snapshot import snapshot
from pydantic import BaseModel, ConfigDict, Field, GetCoreSchemaHandler
from pydantic_core import core_schema
from pydantic_monty import AsyncMonty

from pydantic_ai import (
    Agent,
    DeferredToolRequests,
    DeferredToolResults,
    PendingModelResponse,
    RunContext,
    capture_run_messages,
)
from pydantic_ai.capabilities import (
    AbstractCapability,
    CompactionRequest,
    CompactionResult,
    HandleDeferredToolCalls,
    PrefixTools,
)
from pydantic_ai.durable_exec import UnitRunner
from pydantic_ai.exceptions import ModelRetry, UnexpectedModelBehavior, UserError
from pydantic_ai.messages import (
    CompactionPart,
    ModelMessage,
    ModelMessagesTypeAdapter,
    ModelRequest,
    ModelResponse,
    SystemPromptPart,
    TextPart,
    ToolCallPart,
    ToolReturnPart,
    UserPromptPart,
)
from pydantic_ai.models.function import AgentInfo, FunctionModel
from pydantic_ai.models.test import TestModel
from pydantic_ai.tools import ObjectJsonSchema
from pydantic_ai.usage import RunUsage, UsageLimits
from pydantic_ai_harness._dynamic_workflow_markers import RUN_WORKFLOW_METADATA_KEY
from pydantic_ai_harness._monty_exec import MontyExecutor
from pydantic_ai_harness.code_mode import CodeMode
from pydantic_ai_harness.deny_unanswered import DEFAULT_QUESTION_MESSAGE, DenyUnanswered
from pydantic_ai_harness.dynamic_workflow import (
    AgentRevealPart,
    DynamicWorkflow,
    DynamicWorkflowToolset,
    WorkflowAgent,
    WorkflowCall,
    WorkflowResourceLimits,
)
from pydantic_ai_harness.sub_agents import ParentMessagePart
from tests.function_model_prefix import COMPACTION_REWRITES_HISTORY
from tests.harness._recording_durability import RecordingDurability

from .._deferred_tools import asking_agent, deferring_agent, pending_agent
from ..sub_agents._sent import AGENT_TASK_INSTRUCTIONS, sent_texts, sent_voices
from ._concurrent_sub_agents import EXPECTED, DeferredStarts, build_orchestrator, summarize_model

requires_jsonschema = pytest.mark.skipif(
    importlib.util.find_spec('jsonschema') is None, reason='jsonschema not installed'
)


def _sub_agent(text: str = 'ok', name: str | None = 'sub', description: str | None = None) -> Agent[object, str]:
    return Agent(TestModel(custom_output_text=text), name=name, description=description)


def _wf_agent(text: str = 'ok', name: str | None = 'sub', description: str | None = None) -> WorkflowAgent[object]:
    """Build a `WorkflowAgent` wrapping a trivial `TestModel` sub-agent."""
    return WorkflowAgent(_sub_agent(text, name), description=description)


class Review(BaseModel):
    score: int = Field(description='Score from 0 to 10.')
    note: str


class ScoreValue(BaseModel):
    model_config = ConfigDict(title='Score')

    value: int


class ScoreLabel(BaseModel):
    model_config = ConfigDict(title='Score')

    label: str


def _review_agent(text: dict[str, object] | None = None, name: str | None = 'reviewer') -> Agent[object, Review]:
    return Agent(
        TestModel(custom_output_args=text if text is not None else {'score': 9, 'note': 'great'}),
        name=name,
        output_type=Review,
    )


def _ctx() -> RunContext[object]:
    return RunContext[object](deps=None, model=TestModel(), usage=RunUsage(), prompt=None, messages=[], run_step=1)


def _ctx_with_queue() -> RunContext[object]:
    """A `RunContext` with a live pending-message queue, so `enqueue` (used by reveal) works."""
    return RunContext[object](
        deps=None, model=TestModel(), usage=RunUsage(), prompt=None, messages=[], run_step=1, pending_messages=[]
    )


def _workflow_returns(messages: list[ModelMessage]) -> list[ToolReturnPart]:
    """All `run_workflow` tool returns in `messages`."""
    return [
        p
        for m in messages
        if isinstance(m, ModelRequest)
        for p in m.parts
        if isinstance(p, ToolReturnPart) and p.tool_name == 'run_workflow' and p.outcome != 'retried'
    ]


def _user_prompt_text(messages: list[ModelMessage]) -> str:
    """Join the string user-prompt parts of `messages`."""
    return '\n'.join(
        p.content
        for m in messages
        if isinstance(m, ModelRequest)
        for p in m.parts
        if isinstance(p, UserPromptPart) and isinstance(p.content, str)
    )


def _enqueued_text(ctx: RunContext[object]) -> str:
    """Join the text of every reveal announcement enqueued on `ctx`."""
    return '\n'.join(
        part.content
        for pending in ctx.pending_messages or []
        for message in pending.messages
        for part in message.parts
        if isinstance(part, AgentRevealPart)
    )


async def _run_script(ts: DynamicWorkflowToolset[object], code: str, ctx: RunContext[object] | None = None) -> Any:
    ctx = ctx or _ctx()
    tools = await ts.get_tools(ctx)
    tool = tools[ts.tool_name]
    return await ts.call_tool(ts.tool_name, {'code': code}, ctx, tool)


class _HostInternalOutput:
    pass


class _HostInternalValidated:
    @classmethod
    def __get_pydantic_core_schema__(
        cls, _source_type: object, _handler: GetCoreSchemaHandler
    ) -> core_schema.CoreSchema:
        return core_schema.no_info_after_validator_function(cls._validate, core_schema.str_schema())

    @classmethod
    def _validate(cls, _value: str) -> _HostInternalOutput:
        return _HostInternalOutput()


# --- Construction / wiring -------------------------------------------------


def test_capability_provides_toolset_with_propagated_config() -> None:
    reviewer = _sub_agent(name='reviewer')
    usage_limits = UsageLimits(request_limit=2)
    resource_limits: WorkflowResourceLimits = {'max_memory': 1024}
    cap = DynamicWorkflow[object](
        agents=[reviewer],
        tool_name='orchestrate',
        max_agent_calls=7,
        max_retries=1,
        forward_usage=False,
        inherit_model=True,
        sub_agent_usage_limits=usage_limits,
        resource_limits=resource_limits,
        id='wf',
    )
    toolset = cap.get_toolset()
    assert toolset.agents == [WorkflowAgent(reviewer)]
    assert toolset.tool_name == 'orchestrate'
    assert toolset.max_agent_calls == 7
    assert toolset.max_retries == 1
    assert toolset.forward_usage is False
    assert toolset.inherit_model is True
    assert toolset.sub_agent_usage_limits == usage_limits
    assert toolset.resource_limits == resource_limits
    # The toolset id derives from the capability id for durable execution.
    assert toolset.id == 'wf'


def test_toolset_id_defaults_to_tool_name() -> None:
    ts = DynamicWorkflowToolset[object](agents=[_wf_agent()])
    assert ts.id == 'run_workflow'


def test_not_spec_serializable() -> None:
    # `agents` holds live Agent objects, so the capability opts out of spec construction.
    assert DynamicWorkflow.get_serialization_name() is None


# --- Name resolution -------------------------------------------------------


def test_sandbox_name_falls_back_to_agent_name() -> None:
    ts = DynamicWorkflowToolset[object](agents=[WorkflowAgent(agent=_sub_agent(name='reviewer'))])
    assert set(ts._by_name) == {'reviewer'}  # pyright: ignore[reportPrivateUsage]


def test_explicit_name_overrides_agent_name() -> None:
    # The sandbox handle can differ from the agent's own `name`.
    ts = DynamicWorkflowToolset[object](agents=[WorkflowAgent(agent=_sub_agent(name='reviewer'), name='check')])
    assert set(ts._by_name) == {'check'}  # pyright: ignore[reportPrivateUsage]


def test_workflow_agent_resolved_name() -> None:
    assert WorkflowAgent(agent=_sub_agent(name='reviewer')).resolved_name == 'reviewer'
    assert WorkflowAgent(agent=_sub_agent(name='reviewer'), name='check').resolved_name == 'check'
    assert WorkflowAgent(agent=_sub_agent(name=None)).resolved_name is None


def test_workflow_agent_resolved_description() -> None:
    reviewer = _sub_agent(name='reviewer', description='Agent fallback description.')
    assert WorkflowAgent(reviewer).resolved_description == 'Agent fallback description.'
    assert WorkflowAgent(reviewer, description='Workflow-specific description.').resolved_description == (
        'Workflow-specific description.'
    )
    assert WorkflowAgent(_sub_agent(name='plain')).resolved_description is None


async def test_empty_description_hides_the_agent_description() -> None:
    reviewer = _sub_agent(name='reviewer', description='Internal: talks to the prod database.')
    ts = DynamicWorkflowToolset[object](agents=[WorkflowAgent(reviewer, description='')])
    desc = (await ts.get_tools(_ctx()))['run_workflow'].tool_def.description
    assert desc is not None
    assert 'prod database' not in desc
    assert 'async def reviewer(*, task: str) -> str:' in desc


def test_workflow_agent_accepts_positional_agent() -> None:
    reviewer = _sub_agent(name='reviewer')
    entry = WorkflowAgent(reviewer, description='Reviews code.')
    assert entry.agent is reviewer
    assert entry.resolved_name == 'reviewer'
    assert entry.resolved_description == 'Reviews code.'


# --- Validation ------------------------------------------------------------


def test_invalid_identifier_name_raises() -> None:
    with pytest.raises(UserError, match='cannot be exposed as a sandbox function'):
        DynamicWorkflowToolset[object](agents=[WorkflowAgent(agent=_sub_agent(), name='bad-name')])


def test_keyword_name_raises() -> None:
    # `'class'.isidentifier()` is True, but a Python keyword can't be a sandbox function name --
    # the model could never call it (`await class(...)` is a syntax error). Reject it up front.
    with pytest.raises(UserError, match='cannot be exposed as a sandbox function'):
        DynamicWorkflowToolset[object](agents=[WorkflowAgent(agent=_sub_agent(), name='class')])


def test_empty_agents_raises() -> None:
    with pytest.raises(UserError, match='at least one sub-agent'):
        DynamicWorkflowToolset[object](agents=[])


def test_missing_name_raises() -> None:
    # No explicit name and the agent has no `name` either: nothing to expose as a function.
    with pytest.raises(UserError, match='has no `name`'):
        DynamicWorkflowToolset[object](agents=[WorkflowAgent(agent=_sub_agent(name=None))])


def test_duplicate_name_raises() -> None:
    with pytest.raises(UserError, match='must be unique'):
        DynamicWorkflowToolset[object](agents=[_wf_agent(name='dup'), _wf_agent(name='dup')])


def test_dynamic_workflow_constructor_rejects_invalid_identifier() -> None:
    with pytest.raises(UserError, match='cannot be exposed as a sandbox function'):
        DynamicWorkflow[object](agents=[_sub_agent(name='bad-name')])


def test_dynamic_workflow_constructor_rejects_keyword_name() -> None:
    with pytest.raises(UserError, match='cannot be exposed as a sandbox function'):
        DynamicWorkflow[object](agents=[_sub_agent(name='class')])


def test_dynamic_workflow_constructor_rejects_missing_name() -> None:
    with pytest.raises(UserError, match='has no `name`'):
        DynamicWorkflow[object](agents=[_sub_agent(name=None)])


def test_dynamic_workflow_constructor_rejects_duplicate_names() -> None:
    with pytest.raises(UserError, match='must be unique'):
        DynamicWorkflow[object](agents=[_sub_agent(name='dup'), WorkflowAgent(_sub_agent(name='dup'))])


# --- Catalog rendering / discovery surface ---------------------------------


async def test_raw_agents_in_dynamic_workflow_use_agent_metadata() -> None:
    reviewer = _sub_agent(name='reviewer', description='Reviews code for bugs.')
    cap = DynamicWorkflow[object](agents=[reviewer])
    desc = (await cap.get_toolset().get_tools(_ctx()))['run_workflow'].tool_def.description
    assert desc is not None
    assert 'async def reviewer(*, task: str) -> str:' in desc
    assert '"""Reviews code for bugs."""' in desc


async def test_mixed_raw_agents_and_wrappers_in_dynamic_workflow_catalog() -> None:
    reviewer = _sub_agent(name='reviewer', description='Reviews code for bugs.')
    summarizer = _sub_agent(name='summary_agent', description='Agent-level summary description.')
    cap = DynamicWorkflow[object](
        agents=[
            reviewer,
            WorkflowAgent(summarizer, name='summarizer', description='Summarizes findings for this workflow.'),
        ]
    )
    desc = (await cap.get_toolset().get_tools(_ctx()))['run_workflow'].tool_def.description
    assert desc is not None
    assert 'async def reviewer(*, task: str) -> str:' in desc
    assert '"""Reviews code for bugs."""' in desc
    assert 'async def summarizer(*, task: str) -> str:' in desc
    assert '"""Summarizes findings for this workflow."""' in desc


async def test_wrapper_overrides_agent_name_and_description_in_dynamic_workflow_catalog() -> None:
    reviewer = _sub_agent(name='reviewer', description='Agent-level description.')
    cap = DynamicWorkflow[object](
        agents=[WorkflowAgent(reviewer, name='check', description='Workflow-specific description.')]
    )
    desc = (await cap.get_toolset().get_tools(_ctx()))['run_workflow'].tool_def.description
    assert desc is not None
    assert 'async def check(*, task: str) -> str:' in desc
    assert 'async def reviewer' not in desc
    assert '"""Workflow-specific description."""' in desc
    assert 'Agent-level description.' not in desc


async def test_resolved_description_fallback_visible_in_tool_description() -> None:
    reviewer = _sub_agent(name='reviewer', description='Agent fallback description.')
    ts = DynamicWorkflowToolset[object](agents=[WorkflowAgent(reviewer)])
    desc = (await ts.get_tools(_ctx()))['run_workflow'].tool_def.description
    assert desc is not None
    assert '"""Agent fallback description."""' in desc


async def test_mutating_original_agents_list_after_construction_has_no_effect() -> None:
    agents = [_sub_agent('base-out', 'base')]
    cap = DynamicWorkflow[object](agents=agents)
    agents.append(_sub_agent('extra-out', 'extra'))

    ts = cap.get_toolset()
    desc = (await ts.get_tools(_ctx_with_queue()))['run_workflow'].tool_def.description
    assert desc is not None
    assert 'async def base(*, task: str) -> str:' in desc
    assert 'async def extra' not in desc
    assert await _run_script(ts, "await base(task='x')", _ctx_with_queue()) == 'base-out'


async def test_description_lists_agents_as_functions() -> None:
    ts = DynamicWorkflowToolset[object](
        agents=[
            WorkflowAgent(agent=_review_agent(name='reviewer'), description='Reviews code for bugs.'),
            _wf_agent(name='summarizer', description='Summarizes findings.'),
        ],
        max_agent_calls=7,
    )
    tools = await ts.get_tools(_ctx())
    desc = tools['run_workflow'].tool_def.description
    assert desc is not None
    assert desc == snapshot(
        '''\
Write and run a Python orchestration script in a sandbox to coordinate multiple sub-agents.

Use this to break a task across specialized sub-agents and combine their results in a single step --
fan work out in parallel, chain one agent's output into the next, vote across several, or loop until
done -- instead of delegating to one sub-agent at a time.

The sandbox uses Monty, a subset of Python. Key restrictions:
- **No third-party libraries**.
- **Importable standard-library modules**: `sys`, `typing`, `asyncio`, `math`, `json`, `re`,
  `unicodedata`, `datetime`, `time`, and `random`. Import what you use at the top of the script.
  There is no filesystem or environment access.
- **No clock or randomness**: `datetime.datetime.now()`, `datetime.date.today()`, `time.time()`,
  and unseeded `random` fail. `time.sleep` and `asyncio.sleep` really wait.

Each sub-agent below is an async function. Await it and pass `task` by keyword:
`result = await reviewer(task="...")`, not `reviewer("...")`; all parameters are keyword-only. A
sub-agent returns that agent's output: a string by default, or -- if it has a structured
`output_type` -- a dict, whose fields you read by subscript (`r["field"]`), not attribute
(`r.field`). Each sub-agent call is an independent run with no memory of earlier calls; include all
needed context in `task`. Run several at once with `asyncio.gather` rather than awaiting each
sequentially:

```python
import asyncio
reviews = await asyncio.gather(reviewer(task="check auth"), reviewer(task="check parsing"))
```

`asyncio.gather` accepts positional awaitables but no keyword arguments, including
`return_exceptions=True`. Other task creation and wait APIs are unavailable. A sub-agent failure
surfaces as `RuntimeError`: catch it with `try`/`except RuntimeError`, or let it abort the whole
script and retry.

The last expression's value is captured as the result -- you do **not** need to `print()` it, and
printing produces a string representation, not structured data. Use `print()` only for debug logging.
Return shapes: no print returns the last expression value (or `{}` if it is `None`); print plus a
non-`None` value returns `{"output": "<printed text>", "result": <last expression>}`; print plus
`None` returns `{"output": "<printed text>"}`. If a script fails after some sub-agent calls complete,
bounded previews of up to the 20 most recent results are reported so a retry can reuse untruncated
values.

This run can make at most 7 sub-agent calls in total -- one budget shared across every `run_workflow` call in the run, not per script; plan fan-out width accordingly.

Available sub-agents:

```python
class Review(TypedDict):
    score: int
    """Score from 0 to 10."""
    note: str

async def reviewer(*, task: str) -> Review:
    """Reviews code for bugs."""
    ...

async def summarizer(*, task: str) -> str:
    """Summarizes findings."""
    ...
```\
'''
    )
    assert 'async def reviewer(*, task: str) -> Review:' in desc
    assert 'async def summarizer(*, task: str) -> str:' in desc
    assert 'score: int' in desc


async def test_descriptions_override() -> None:
    ts = DynamicWorkflowToolset[object](agents=[_wf_agent(name='reviewer', description='Reviews code for bugs.')])
    tools = await ts.get_tools(_ctx())
    desc = tools['run_workflow'].tool_def.description
    assert desc is not None
    assert '"""Reviews code for bugs."""' in desc
    assert 'async def reviewer(*, task: str) -> str:' in desc


async def test_missing_output_schema_falls_back_to_any(monkeypatch: pytest.MonkeyPatch) -> None:
    sub = _sub_agent(name='quirky')

    def broken_output_json_schema(output_type: object = None) -> dict[str, Any]:
        raise RuntimeError('schema unavailable')

    monkeypatch.setattr(sub, 'output_json_schema', broken_output_json_schema)
    ts = DynamicWorkflowToolset[object](agents=[WorkflowAgent(agent=sub)])
    tools = await ts.get_tools(_ctx())
    desc = tools['run_workflow'].tool_def.description
    assert desc is not None
    assert 'async def quirky(*, task: str) -> Any:' in desc


@pytest.mark.parametrize(
    ('output_type', 'return_type'),
    [
        ([str, DeferredToolRequests], 'str'),
        (str | DeferredToolRequests, 'str'),
        ([Review, DeferredToolRequests], 'Review'),
        ([str, PendingModelResponse], 'str'),
    ],
    ids=['list', 'union', 'structured', 'pending'],
)
async def test_signature_leaves_out_deferred_tool_requests(output_type: Any, return_type: str) -> None:
    # The script cannot approve tools or resume a sub-agent run, so the marker is not a return
    # type it can receive.
    sub: Agent[object, Any] = Agent(TestModel(), name='approver', output_type=output_type)
    ts = DynamicWorkflowToolset[object](agents=[WorkflowAgent(agent=sub)])
    desc = (await ts.get_tools(_ctx()))['run_workflow'].tool_def.description
    assert desc is not None
    assert 'DeferredToolRequests' not in desc
    assert 'PendingModelResponse' not in desc
    assert f'async def approver(*, task: str) -> {return_type}:' in desc


async def test_tool_def_is_sequential_with_code_metadata() -> None:
    # `sequential=True` is what serializes two `run_workflow` calls in one model response;
    # dropping it would let them race the shared per-run budget counter.
    ts = DynamicWorkflowToolset[object](agents=[_wf_agent()], max_retries=5)
    tool = (await ts.get_tools(_ctx()))['run_workflow']
    assert tool.tool_def.sequential is True
    assert tool.tool_def.metadata == {
        'code_arg_name': 'code',
        'code_arg_language': 'python',
        RUN_WORKFLOW_METADATA_KEY: True,
    }
    # The configured retry budget must reach the served tool, not just sit on the toolset.
    assert tool.max_retries == 5


async def test_custom_tool_name() -> None:
    ts = DynamicWorkflowToolset[object](agents=[_wf_agent()], tool_name='orchestrate')
    tools = await ts.get_tools(_ctx())
    assert set(tools) == {'orchestrate'}


# --- Execution -------------------------------------------------------------


async def test_single_sub_agent_call() -> None:
    ts = DynamicWorkflowToolset[object](agents=[_wf_agent('looks good', 'reviewer')])
    out = await _run_script(ts, "await reviewer(task='check')")
    assert out == 'looks good'


@pytest.mark.parametrize(
    'code',
    [
        pytest.param('import time\ntime.sleep(0.01)', id='time.sleep'),
        pytest.param('import asyncio\nawait asyncio.sleep(0.01)', id='asyncio.sleep'),
    ],
)
async def test_sleep_completes_without_an_os_handler(code: str) -> None:
    """Workflows have no OS handler; the executor answers sleeps itself instead of reporting them unsupported."""
    ts = DynamicWorkflowToolset[object](agents=[_wf_agent()])
    out = await _run_script(ts, f'{code}\n"awake"')
    assert out == 'awake'


async def test_sleeps_are_charged_to_max_duration_seconds() -> None:
    ts = DynamicWorkflowToolset[object](agents=[_wf_agent()], resource_limits={'max_duration_seconds': 1})
    with pytest.raises(ModelRetry, match=r'TimeoutError: sleeping 5s would exceed the 1s this code may sleep'):
        await _run_script(ts, 'import time\ntime.sleep(5)')


async def test_parallel_fan_out() -> None:
    ts = DynamicWorkflowToolset[object](agents=[_wf_agent('r', 'reviewer'), _wf_agent('s', 'summarizer')])
    code = "import asyncio\nawait asyncio.gather(reviewer(task='a'), reviewer(task='b'), summarizer(task='c'))"
    out = await _run_script(ts, code)
    assert out == ['r', 'r', 's']


async def test_chaining() -> None:
    ts = DynamicWorkflowToolset[object](agents=[_wf_agent('done', 'sub')])
    code = "a = await sub(task='one')\nb = await sub(task='two: ' + a)\n[a, b]"
    out = await _run_script(ts, code)
    assert out == ['done', 'done']


async def test_structured_output_arrives_as_dict() -> None:
    reviewer = _review_agent({'score': 9, 'note': 'great'}, name='reviewer')
    ts = DynamicWorkflowToolset[object](agents=[WorkflowAgent(agent=reviewer)])
    out = await _run_script(ts, "r = await reviewer(task='x')\nr['score']")
    assert out == 9


_FINDING_SCHEMA_CODE = """\
finding = await researcher(task='x', output_schema={
    'type': 'object',
    'properties': {
        'claim': {'type': 'string', 'title': 'Claim', 'description': 'One finding.', 'default': '', 'examples': ['x']},
        'confidence': {'type': 'number'},
    },
    'required': ['claim', 'confidence'],
})
[finding['claim'], finding['confidence']]"""


def test_allow_output_schema_requires_jsonschema(monkeypatch: pytest.MonkeyPatch) -> None:
    find_spec = importlib.util.find_spec

    def find_spec_without_jsonschema(name: str, package: str | None = None) -> ModuleSpec | None:
        return None if name == 'jsonschema' else find_spec(name, package)

    monkeypatch.setattr(importlib.util, 'find_spec', find_spec_without_jsonschema)
    with pytest.raises(
        UserError,
        match=re.escape('`WorkflowAgent(allow_output_schema=True)` validates outputs with the `jsonschema` package'),
    ):
        WorkflowAgent(_sub_agent(), allow_output_schema=True)


@requires_jsonschema
async def test_output_schema_sets_the_call_output_type() -> None:
    seen_schemas: list[ObjectJsonSchema] = []

    def researcher_fn(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        (output_tool,) = info.output_tools
        seen_schemas.append(output_tool.parameters_json_schema)
        return ModelResponse(
            parts=[ToolCallPart(output_tool.name, {'claim': 'water is wet', 'confidence': 0.9})],
        )

    researcher: Agent[object, str] = Agent(FunctionModel(researcher_fn), name='researcher')
    ts = DynamicWorkflowToolset[object](agents=[WorkflowAgent(agent=researcher, allow_output_schema=True)])
    assert await _run_script(ts, _FINDING_SCHEMA_CODE) == ['water is wet', 0.9]
    assert seen_schemas == snapshot(
        [
            {
                'type': 'object',
                'properties': {
                    'claim': {
                        'default': '',
                        'description': 'One finding.',
                        'examples': ['x'],
                        'title': 'Claim',
                        'type': 'string',
                    },
                    'confidence': {'type': 'number'},
                },
                'required': ['claim', 'confidence'],
            }
        ]
    )


@requires_jsonschema
async def test_output_schema_replaces_a_structured_output_type() -> None:
    reviewer = _review_agent({'claim': 'c', 'confidence': 1}, name='researcher')
    ts = DynamicWorkflowToolset[object](agents=[WorkflowAgent(agent=reviewer, allow_output_schema=True)])
    assert await _run_script(ts, _FINDING_SCHEMA_CODE) == ['c', 1]


@requires_jsonschema
async def test_output_schema_is_type_checked_per_call() -> None:
    # Without `output_schema`, the call still returns the agent's own `str`, which takes no string key.
    ts = DynamicWorkflowToolset[object](agents=[WorkflowAgent(_sub_agent(name='researcher'), allow_output_schema=True)])
    with pytest.raises(ModelRetry, match='Type error in workflow'):
        await _run_script(ts, "r = await researcher(task='x')\nr['claim']")
    with pytest.raises(ModelRetry, match='Type error in workflow'):
        await _run_script(ts, "await researcher(task='x', output_schema='object')")


@requires_jsonschema
async def test_output_schema_is_shown_only_for_agents_that_allow_it() -> None:
    ts = DynamicWorkflowToolset[object](
        agents=[WorkflowAgent(_sub_agent(name='researcher'), allow_output_schema=True), _wf_agent(name='plain')]
    )
    desc = (await ts.get_tools(_ctx()))['run_workflow'].tool_def.description
    assert desc is not None
    assert 'A sub-agent with an `output_schema` overload can return a result in a shape you choose' in desc
    assert (
        'Keep it within 1,000 values, 64,000 bytes, 32 levels deep, 16 `anyOf`/`allOf`/`oneOf` options in total,\n'
        '64 `enum` entries in total, and 64 `properties`/`required` entries under `items` and `additionalProperties`.'
    ) in desc
    assert desc.split('Available sub-agents:\n\n')[1] == snapshot("""\
```python
@overload
async def researcher(*, task: str) -> str:
    ...

@overload
async def researcher(*, task: str, output_schema: dict[str, Any]) -> dict[str, Any]:
    ...

async def researcher(*, task: str, output_schema: dict[str, Any] | None = None) -> Any:
    ...

async def plain(*, task: str) -> str:
    ...
```\
""")
    with pytest.raises(ModelRetry, match='Type error in workflow'):
        await _run_script(ts, "await plain(task='x', output_schema={'type': 'object'})")
    # Smuggled through `json.loads` (typed `Any`), so only the runtime guard can catch it.
    with pytest.raises(ModelRetry, match=r'plain\(\) got unexpected keyword argument\(s\): output_schema; only task'):
        await _run_script(ts, 'import json\nawait plain(task="x", **json.loads(\'{"output_schema": {}}\'))')


async def test_tool_description_is_unchanged_without_output_schema() -> None:
    ts = DynamicWorkflowToolset[object](agents=[_wf_agent()])
    desc = (await ts.get_tools(_ctx()))['run_workflow'].tool_def.description
    assert desc is not None
    assert 'output_schema' not in desc


@requires_jsonschema
async def test_output_schema_fails_the_call_on_an_agent_with_output_validators() -> None:
    validated = _sub_agent(name='validated')
    validated.output_validator(lambda output: output)

    def failing_model(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        raise UserError('unrelated configuration failure')

    misconfigured: Agent[object, str] = Agent(FunctionModel(failing_model), name='misconfigured')
    ts = DynamicWorkflowToolset[object](
        agents=[
            WorkflowAgent(agent=validated, allow_output_schema=True),
            WorkflowAgent(agent=misconfigured, allow_output_schema=True),
        ]
    )
    code = """\
plain = await validated(task='x')
try:
    await validated(task='x', output_schema={'type': 'object'})
except RuntimeError as e:
    validator_error = str(e)
try:
    await misconfigured(task='x', output_schema={'type': 'object'})
except RuntimeError as e:
    other_error = str(e)
[plain, validator_error, other_error]"""
    assert await _run_script(ts, code) == snapshot(
        [
            'ok',
            "sub-agent 'validated' raised UserError; it has output validators and cannot take output_schema, "
            'so call it without one',
            "sub-agent 'misconfigured' raised UserError",
        ]
    )


_DEFS_SCHEMA = '{"type": "object", "$defs": {"A": {"type": "string"}}, "properties": {"a": {"$ref": "#/$defs/A"}}}'
_POINTER_SCHEMA = '{"type": "object", "properties": {"a": {"type": "string"}, "b": {"$ref": "#/properties/a"}}}'


@pytest.mark.parametrize(
    ('schema', 'error'),
    [
        ('"object"', 'schema: Input should be a valid dictionary'),
        ('{"type": "string"}', 'type: must be "object"'),
        (_DEFS_SCHEMA, 'properties.a.$ref: Extra inputs are not permitted; $defs: Extra inputs are not permitted'),
        (_POINTER_SCHEMA, 'properties.b.$ref: Extra inputs are not permitted'),
        ('{"$ref": "#"}', '$ref: Extra inputs are not permitted'),
        (
            '{"type": "object", "required": ["a", "a"]}',
            "`StructuredDict(validate=True)` got an invalid JSON schema: ['a', 'a'] has non-unique elements",
        ),
        (
            '{"type": "object", "properties": {"a": {"pattern": "a"}}}',
            'properties.a.pattern: Extra inputs are not permitted',
        ),
        (
            '{"type": "object", "properties": {"a": ' * 17 + '{"type": "string"}' + '}}' * 17,
            'it nests more than 32 levels deep',
        ),
    ],
    ids=[
        'not-a-dict',
        'not-an-object',
        'defs',
        'pointer',
        'top-level-ref',
        'invalid-for-metaschema',
        'unsupported-keyword',
        'too-deep',
    ],
)
@requires_jsonschema
async def test_unusable_output_schema_rejected_before_budget_is_spent(schema: str, error: str) -> None:
    # Smuggled through `json.loads` (typed `Any`), so only the runtime guard can catch it.
    ts = DynamicWorkflowToolset[object](
        agents=[WorkflowAgent(_sub_agent(), allow_output_schema=True)], max_agent_calls=1
    )
    with pytest.raises(ModelRetry) as exc_info:
        await _run_script(ts, f'import json\nawait sub(task="x", output_schema=json.loads({schema!r}))')
    assert f'TypeError: sub() output_schema is not usable: {error}' in str(exc_info.value)
    assert await _run_script(ts, "await sub(task='x')") == 'ok'


_KITCHEN_SINK_SCHEMA = {
    'type': 'object',
    'properties': {
        'name': {'type': 'string'},
        'count': {'type': 'integer'},
        'score': {'type': 'number'},
        'ok': {'type': 'boolean'},
        'note': {'type': ['string', 'null']},
        'tags': {'type': 'array', 'items': {'type': 'string'}},
        'kind': {'enum': ['a', 'b']},
        'version': {'const': 1},
        'flag': {'const': True},
        'pair': {'const': [1, {'k': True}]},
        'ref': {'anyOf': [{'type': 'string'}, {'type': 'integer'}]},
        'meta': {'type': 'object', 'additionalProperties': {'type': 'string'}},
        'open': {'type': 'object'},
        'anything': {},
    },
    'required': ['name', 'count'],
    'additionalProperties': False,
}


@pytest.mark.parametrize(
    'code',
    [
        """\
s = {'type': 'string'}
for _ in range(12):
    s = {'type': 'object', 'properties': {'a': s, 'b': s}}
await sub(task='x', output_schema=s)""",
        "await sub(task='x', output_schema={'type': 'object', 'examples': [0] * 10_000})",
    ],
    ids=['shared-dict', 'wide-list'],
)
@requires_jsonschema
async def test_output_schema_reusing_a_dict_is_rejected_before_it_expands(code: str) -> None:
    ts = DynamicWorkflowToolset[object](agents=[WorkflowAgent(_sub_agent(), allow_output_schema=True)])
    with pytest.raises(ModelRetry, match='output_schema is not usable: it has more than 1000 values'):
        await _run_script(ts, code)


@pytest.mark.parametrize(
    ('code', 'match'),
    [
        (
            """\
options = [{'type': 'object'} for _ in range(9)]
await sub(task='x', output_schema={'type': 'object', 'anyOf': options, 'properties': {'a': {'oneOf': options}}})""",
            'output_schema is not usable: it has more than 16 anyOf, allOf and oneOf options',
        ),
        (
            "await sub(task='x', output_schema={'type': 'object', 'properties': {'a': {'enum': list(range(65))}}})",
            'output_schema is not usable: it has more than 64 enum values',
        ),
        (
            """\
branch = {'enum': list(range(10))}
await sub(task='x', output_schema={'type': 'object', 'properties': {'a': {'allOf': [branch for _ in range(7)]}}})""",
            'output_schema is not usable: it has more than 64 enum values',
        ),
        (
            """\
props = {f'k{i}': {'type': 'string'} for i in range(65)}
await sub(task='x', output_schema={'type': 'object', 'properties': {'rows': {'type': 'array', 'items': {'type': 'object', 'properties': props}}}})""",
            'output_schema is not usable: array item and additionalProperties schemas have more than 64 properties and '
            'required entries',
        ),
        (
            """\
req = [f'k{i}' for i in range(65)]
await sub(task='x', output_schema={'type': 'object', 'properties': {'rows': {'type': 'array', 'items': {'type': 'object', 'required': req}}}})""",
            'output_schema is not usable: array item and additionalProperties schemas have more than 64 properties and '
            'required entries',
        ),
        (
            """\
req = [f'k{i}' for i in range(65)]
await sub(task='x', output_schema={'type': 'object', 'additionalProperties': {'type': 'object', 'required': req}})""",
            'output_schema is not usable: array item and additionalProperties schemas have more than 64 properties and '
            'required entries',
        ),
    ],
    ids=[
        'combinators',
        'enum',
        'enum-across-allof',
        'item-properties',
        'item-required',
        'additional-properties-required',
    ],
)
@requires_jsonschema
async def test_output_schema_with_too_many_options_is_rejected(code: str, match: str) -> None:
    # Every option is checked against the same output value, so their caps bound the work per value.
    ts = DynamicWorkflowToolset[object](agents=[WorkflowAgent(_sub_agent(), allow_output_schema=True)])
    with pytest.raises(ModelRetry, match=match):
        await _run_script(ts, code)


@requires_jsonschema
async def test_output_schema_allows_multiple_small_enums() -> None:
    result = {'status': 'open', 'severity': 'high', 'category': 'bug'}

    def researcher_fn(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        (output_tool,) = info.output_tools
        return ModelResponse(parts=[ToolCallPart(output_tool.name, result)])

    researcher: Agent[object, str] = Agent(FunctionModel(researcher_fn), name='researcher')
    ts = DynamicWorkflowToolset[object](agents=[WorkflowAgent(researcher, allow_output_schema=True)])
    code = """\
await researcher(task='x', output_schema={
    'type': 'object',
    'properties': {
        'status': {'enum': ['open', 'triaged', 'in_progress', 'blocked', 'closed']},
        'severity': {'enum': ['low', 'medium', 'high', 'critical', 'urgent']},
        'category': {'enum': ['bug', 'feat', 'docs', 'perf', 'sec', 'ci', 'test', 'chore']},
    },
    'required': ['status', 'severity', 'category'],
})"""
    assert await _run_script(ts, code) == result


@requires_jsonschema
async def test_repeated_rejected_output_schemas_stop_compiling() -> None:
    ts = DynamicWorkflowToolset[object](
        agents=[WorkflowAgent(_sub_agent(), allow_output_schema=True)], max_agent_calls=2
    )
    # Catching the error in a loop: 8 `TypeError`s from compilation, then `RuntimeError` from the cap.
    caught_code = """\
errors = []
for _ in range(12):
    try:
        await sub(task='x', output_schema={'type': 'string'})
    except Exception as e:
        errors.append(type(e).__name__)
assert errors == ['TypeError'] * 8 + ['RuntimeError'] * 4, errors"""
    out = await _run_script(ts, caught_code)
    assert out == {
        'error': (
            'This workflow call hit the limit of 8 rejected output_schema attempts. '
            'Fix the schema or call without output_schema in a new script.'
        ),
        'last_error': 'The workflow caught the schema-attempt limit error and completed.',
        'completed': [],
    }
    # Leaving the 9th attempt uncaught returns the same error result with the traceback.
    uncaught_code = """\
for _ in range(8):
    try:
        await sub(task='x', output_schema={'type': 'string'})
    except TypeError:
        pass
await sub(task='x', output_schema={'type': 'string'})"""
    uncaught_out = await _run_script(ts, uncaught_code)
    assert isinstance(uncaught_out, dict)
    assert 'hit the limit of 8 rejected output_schema attempts' in uncaught_out['error']
    assert 'hit the limit of 8 rejected output_schema attempts' in uncaught_out['last_error']
    # Neither run spent the sub-agent call budget, so a fresh script can still call the sub-agent.
    assert await _run_script(ts, "await sub(task='x')") == 'ok'

    # Once `max_agent_calls` is spent, an invalid `output_schema` hits the budget error instead of compiling.
    spent = DynamicWorkflowToolset[object](
        agents=[WorkflowAgent(_sub_agent(), allow_output_schema=True)], max_agent_calls=1
    )
    spent_code = """\
await sub(task='x')
try:
    await sub(task='y', output_schema={'type': 'string'})
except Exception as e:
    assert type(e).__name__ == 'RuntimeError', type(e).__name__
    assert 'budget' in str(e), str(e)"""
    spent_out = await _run_script(spent, spent_code)
    assert isinstance(spent_out, dict)
    assert 'exhausted its sub-agent call budget' in spent_out['error']
    assert spent_out['last_error'] == (
        'The workflow caught the budget error and completed after exhausting the sub-agent budget.'
    )


@pytest.mark.parametrize(
    'code',
    [
        "await sub(task='x', output_schema={'type': 'object', 'description': 'a' * 65_000})",
        "await sub(task='x', output_schema={'type': 'object', 'properties': {'k' * 65_000: {'type': 'string'}}})",
        "await sub(task='x', output_schema={'type': 'object', 'description': '😀' * 20_000})",
        "await sub(task='x', output_schema={'type': 'object', 'properties': {'n': {'const': 10 ** 70_000}}})",
        "await sub(task='x', output_schema={'type': 'object', 'properties': {'b': {'const': b'x' * 65_000}}})",
    ],
    ids=['large-description', 'large-key', 'multibyte-utf8', 'large-int', 'large-bytes'],
)
@requires_jsonschema
async def test_output_schema_exceeding_byte_limit_is_rejected(code: str) -> None:
    ts = DynamicWorkflowToolset[object](
        agents=[WorkflowAgent(_sub_agent(), allow_output_schema=True)], max_agent_calls=1
    )
    with pytest.raises(ModelRetry, match='output_schema is not usable: it exceeds 64000 bytes'):
        await _run_script(ts, code)
    assert await _run_script(ts, "await sub(task='x')") == 'ok'


@requires_jsonschema
async def test_output_schema_preserves_integer_constraint_precision() -> None:
    attempts = 0
    bad = {'min_val': 9_007_199_254_740_992, 'even_val': 9_007_199_254_740_993}
    good = {'min_val': 9_007_199_254_740_993, 'even_val': 9_007_199_254_740_994}

    def researcher_fn(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        nonlocal attempts
        attempts += 1
        (output_tool,) = info.output_tools
        return ModelResponse(parts=[ToolCallPart(output_tool.name, bad if attempts == 1 else good)])

    researcher: Agent[object, str] = Agent(FunctionModel(researcher_fn), name='researcher')
    ts = DynamicWorkflowToolset[object](agents=[WorkflowAgent(researcher, allow_output_schema=True)])
    code = """\
await researcher(task='x', output_schema={
    'type': 'object',
    'properties': {
        'min_val': {'type': 'integer', 'minimum': 9007199254740993},
        'even_val': {'type': 'integer', 'multipleOf': 2},
    },
    'required': ['min_val', 'even_val'],
})"""
    assert await _run_script(ts, code) == good
    assert attempts == 2


@requires_jsonschema
async def test_output_not_matching_the_schema_is_retried() -> None:
    bad = {
        'extra': 1,
        'flag': 1,
        'pair': [1, {'k': 1}],
        'count': True,
        'score': 'x',
        'ok': 1,
        'note': 3,
        'tags': ['a', 2],
        'kind': 'c',
        'version': 2,
        'ref': 1.5,
        'meta': {'k': 1},
    }
    good = {
        'name': 'n',
        'count': 1.0,
        'flag': True,
        'pair': [1.0, {'k': True}],
        'score': 0.5,
        'ok': True,
        'note': None,
        'tags': ['a'],
        'kind': 'a',
        'version': 1.0,
        'ref': 'r',
        'meta': {'k': 'v'},
        'open': {'x': 1},
        'anything': [1],
    }
    retry_prompts: list[object] = []

    def researcher_fn(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        retry_prompts.extend(
            part.content
            for message in messages
            if isinstance(message, ModelRequest)
            for part in message.parts
            if isinstance(part, ToolReturnPart) and part.outcome == 'retried'
        )
        (output_tool,) = info.output_tools
        return ModelResponse(parts=[ToolCallPart(output_tool.name, good if retry_prompts else bad)])

    researcher: Agent[object, str] = Agent(FunctionModel(researcher_fn), name='researcher')
    ts = DynamicWorkflowToolset[object](agents=[WorkflowAgent(researcher, allow_output_schema=True)])
    code = f'await researcher(task="x", output_schema={_KITCHEN_SINK_SCHEMA!r})'
    assert await _run_script(ts, code) == good
    assert retry_prompts == snapshot(
        [
            [
                {
                    'type': 'json_schema_mismatch',
                    'loc': [],
                    'msg': "Output does not match the JSON schema: 'name' is a required property; Additional properties are not allowed ('extra' was unexpected); at `count`: True is not of type 'integer'; at `flag`: True was expected; at `kind`: 'c' is not one of ['a', 'b']; at `meta.k`: 1 is not of type 'string'; at `note`: 3 is not of type 'string', 'null'; at `ok`: 1 is not of type 'boolean'; at `pair`: [1, {'k': True}] was expected; at `ref`: 1.5 is not valid under any of the given schemas (closest: at `ref`: 1.5 is not of type 'string'); at `score`: 'x' is not of type 'number'; at `tags.1`: 2 is not of type 'string'; at `version`: 1 was expected",
                    'input': {
                        'extra': 1,
                        'flag': 1,
                        'pair': [1, {'k': 1}],
                        'count': True,
                        'score': 'x',
                        'ok': 1,
                        'note': 3,
                        'tags': ['a', 2],
                        'kind': 'c',
                        'version': 2,
                        'ref': 1.5,
                        'meta': {'k': 1},
                    },
                }
            ]
        ]
    )


async def test_via_agent_run_end_to_end() -> None:
    observed_returns: list[Any] = []
    seen_tools: list[list[str]] = []

    def model_fn(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        seen_tools.append([td.name for td in info.function_tools])
        ret = next(iter(_workflow_returns(messages)), None)
        if ret is not None:
            observed_returns.append(ret.content)
            return ModelResponse(parts=[TextPart(f'done: {ret.content}')])
        code = "import asyncio\nresults = await asyncio.gather(reviewer(task='a'), reviewer(task='b'))\nresults"
        return ModelResponse(parts=[ToolCallPart(tool_name='run_workflow', args={'code': code})])

    reviewer = _sub_agent('reviewed', 'reviewer')
    agent: Agent[object, str] = Agent(
        FunctionModel(model_fn), capabilities=[DynamicWorkflow[object](agents=[reviewer])]
    )
    result = await agent.run('please review')
    # Model is shown only the orchestration tool, not the sub-agents directly.
    assert seen_tools[0] == ['run_workflow']
    assert observed_returns == [['reviewed', 'reviewed']]
    assert result.output == "done: ['reviewed', 'reviewed']"


async def test_budget_terminal_result_arrives_as_tool_return_end_to_end() -> None:
    observed_returns: list[ToolReturnPart] = []

    def model_fn(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        ret = next(iter(_workflow_returns(messages)), None)
        if ret is not None:
            observed_returns.append(ret)
            return ModelResponse(parts=[TextPart('done')])
        return ModelResponse(
            parts=[
                ToolCallPart(
                    tool_name='run_workflow',
                    args={'code': "await counted(task='first')\nawait counted(task='second')"},
                )
            ]
        )

    counted = _sub_agent('counted-result', 'counted')
    agent: Agent[object, str] = Agent(
        FunctionModel(model_fn),
        capabilities=[DynamicWorkflow[object](agents=[counted], max_agent_calls=1)],
    )

    result = await agent.run('run over budget')
    assert result.output == 'done'
    assert len(observed_returns) == 1
    terminal = observed_returns[0]
    assert isinstance(terminal, ToolReturnPart)

    class TerminalResult(BaseModel):
        error: str
        completed: list[str]

    terminal_payload: object = terminal.content
    terminal_result = TerminalResult.model_validate(terminal_payload)
    assert 'budget' in terminal_result.error
    assert terminal_result.completed == ['counted(task="first") -> "counted-result"']
    retry_parts = [
        p
        for m in result.all_messages()
        if isinstance(m, ModelRequest)
        for p in m.parts
        if isinstance(p, ToolReturnPart) and p.outcome == 'retried' and p.tool_name == 'run_workflow'
    ]
    assert retry_parts == []


# --- Budget and guards -----------------------------------------------------


async def test_max_agent_calls_enforced_exactly() -> None:
    runs: list[str] = []

    def model_fn(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        runs.append('x')
        return ModelResponse(parts=[TextPart('ok')])

    counted: Agent[object, str] = Agent(FunctionModel(model_fn), name='counted')
    ts = DynamicWorkflowToolset[object](agents=[WorkflowAgent(agent=counted)], max_agent_calls=2)
    code = 'for i in range(5):\n    await counted(task=str(i))'
    # Budget exhaustion returns a terminal result (not a retry that can never succeed).
    out = await _run_script(ts, code)
    assert isinstance(out, dict)
    assert 'budget' in out['error']
    assert out['completed'] == ['counted(task="0") -> "ok"', 'counted(task="1") -> "ok"']
    # Exactly the budget ran before the next call was refused.
    assert len(runs) == 2


async def test_max_agent_calls_exact_under_concurrent_fan_out() -> None:
    runs: list[str] = []

    def model_fn(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        runs.append('x')
        return ModelResponse(parts=[TextPart('ok')])

    counted: Agent[object, str] = Agent(FunctionModel(model_fn), name='counted')
    ts = DynamicWorkflowToolset[object](agents=[WorkflowAgent(agent=counted)], max_agent_calls=3)
    # Fan eight calls out concurrently: the await-free check-then-increment must admit exactly the
    # budget (3), not race past it. A regression inserting an `await` before the increment fails here.
    code = 'import asyncio\nawait asyncio.gather(*[counted(task=str(i)) for i in range(8)])'
    out = await _run_script(ts, code)
    # Read `completed` before the `isinstance` narrow: it keeps the value typed rather than widening
    # every dict subscript to an unknown element type under pyright strict.
    completed: list[str] = out['completed']
    assert isinstance(out, dict)
    assert 'budget' in out['error']
    # Which three of the eight concurrent calls win the budget race, and the order they finish in,
    # are both scheduler-dependent (3.14 admits them in a different order than 3.13). The invariant
    # under test is the count: exactly the budget ran, each exactly once, before the rest were refused.
    assert len(completed) == 3
    assert len(set(completed)) == 3
    assert all(re.fullmatch(r'counted\(task="\d+"\) -> "ok"', entry) for entry in completed)
    assert len(runs) == 3


async def test_budget_terminal_result_keeps_surfaced_error_detail() -> None:
    # When the budget is exhausted in the same batch as an unrelated sub-agent failure, the
    # terminal result leads with the budget message and demotes the surfaced error to
    # `last_error`. Which of the batch's failures surfaces first inside the sandbox is
    # scheduler-dependent (the unrelated ValueError or the budget refusal), so assert the
    # invariant shape, not the specific failure.
    def boom(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        raise ValueError('kaboom')

    bad: Agent[object, str] = Agent(FunctionModel(boom), name='bad')
    ts = DynamicWorkflowToolset[object](agents=[_wf_agent('ok', 'good'), WorkflowAgent(agent=bad)], max_agent_calls=2)
    code = "import asyncio\nawait asyncio.gather(good(task='x'), bad(task='y'), good(task='z'))"
    out = await _run_script(ts, code)
    assert isinstance(out, dict)
    assert out['error'] == (
        'This run exhausted its sub-agent call budget (2). Conclude using the results already gathered; '
        'further sub-agent calls in this run will be refused.'
    )
    assert 'sub-agent' in out['last_error']
    assert out['completed'] == ['good(task="x") -> "ok"']


def test_max_agent_calls_must_be_positive() -> None:
    with pytest.raises(UserError, match='max_agent_calls'):
        DynamicWorkflowToolset[object](agents=[_wf_agent()], max_agent_calls=0)


def test_dynamic_workflow_constructor_rejects_bad_settings() -> None:
    # The error points at the capability, not at the later `Agent(...)` that builds its toolset.
    with pytest.raises(UserError, match='max_agent_calls'):
        DynamicWorkflow[object](agents=[_sub_agent()], max_agent_calls=0)
    with pytest.raises(UserError, match='Unknown `resource_limits` key'):
        DynamicWorkflow[object](
            agents=[_sub_agent()],
            resource_limits={'max_durations_secs': 5},  # pyright: ignore[reportArgumentType]
        )


async def test_budget_shared_across_run_workflow_calls_in_one_run() -> None:
    # The description's headline claim: one budget shared across every `run_workflow` call in
    # the run, not per script. A second script on the same per-run instance sees the remainder.
    ts = DynamicWorkflowToolset[object](agents=[_wf_agent()], max_agent_calls=2)
    ctx = _ctx()
    assert await _run_script(ts, "await sub(task='a')", ctx) == 'ok'
    out = await _run_script(ts, "import asyncio\nawait asyncio.gather(sub(task='b'), sub(task='c'))", ctx)
    # Read `completed` before the `isinstance` narrow so pyright keeps the element type.
    completed: list[str] = out['completed']
    assert isinstance(out, dict)
    assert 'budget' in out['error']
    # Only one of the second script's two calls fit in the remaining budget.
    assert len(completed) == 1


async def test_nested_sub_agent_is_not_offered_a_workflow_end_to_end() -> None:
    # The real claim behind the contextvar: a sub-agent that itself carries a DynamicWorkflow
    # capability -- dispatched through the executor's `ensure_future` (the same context-copy
    # path `asyncio.gather` uses) -- is not offered `run_workflow` while it runs inside a
    # workflow, and the same agent run on its own still is.
    leaf = _sub_agent('leaf-done', 'leaf')
    offered: list[list[str]] = []

    def inner_fn(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        offered.append([tool.name for tool in info.function_tools])
        return ModelResponse(parts=[TextPart('inner done')])

    inner: Agent[object, str] = Agent(
        FunctionModel(inner_fn),
        name='inner',
        capabilities=[DynamicWorkflow[object](agents=[leaf])],
    )
    ts = DynamicWorkflowToolset[object](agents=[WorkflowAgent(agent=inner)])
    assert await _run_script(ts, "await inner(task='go')") == 'inner done'
    await inner.run('go')
    assert offered == [[], ['run_workflow']]


async def test_unknown_agent_rejected_by_type_check() -> None:
    # An unresolved name can't evade the static check, so it never reaches the sandbox.
    ts = DynamicWorkflowToolset[object](agents=[_wf_agent()])
    with pytest.raises(ModelRetry, match='Type error in workflow'):
        await _run_script(ts, "await nonexistent(task='x')")


async def test_missing_task_kwarg() -> None:
    # `**` through `json.loads` (typed `Any`) evades the static check; the runtime guard
    # must still reject the call before the budget is touched.
    ts = DynamicWorkflowToolset[object](agents=[_wf_agent()])
    with pytest.raises(ModelRetry, match='missing required keyword argument'):
        await _run_script(ts, "import json\nawait sub(**json.loads('{}'))")


async def test_positional_sub_agent_call_is_rejected() -> None:
    # Keyword-only `task` is enforced statically, before any sandbox execution.
    ts = DynamicWorkflowToolset[object](agents=[_wf_agent()])
    with pytest.raises(ModelRetry, match='Type error in workflow'):
        await _run_script(ts, "await sub('x')")


async def test_extra_kwargs_rejected() -> None:
    # An extra kwarg must not be silently dropped -- the model needs to know it was ignored.
    # Smuggled through `**json.loads(...)` so the static check can't catch it first.
    ts = DynamicWorkflowToolset[object](agents=[_wf_agent()])
    with pytest.raises(ModelRetry, match='unexpected keyword argument'):
        await _run_script(ts, "import json\nawait sub(task='x', **json.loads('{\"foo\": 1}'))")


async def test_non_str_task_rejected() -> None:
    # A non-string task (a dict/list would otherwise be silently smeared into message parts).
    # `json.loads` returns `Any`, so only the runtime guard can catch this.
    ts = DynamicWorkflowToolset[object](agents=[_wf_agent()])
    with pytest.raises(ModelRetry, match='task must be a string'):
        await _run_script(ts, 'import json\nawait sub(task=json.loads(\'{"k": "v"}\'))')


async def test_type_error_caught_before_budget_is_spent() -> None:
    # A statically-detectable mistake costs a retry but no sub-agent budget: the full
    # budget is still available to a corrected script on the same toolset instance.
    ts = DynamicWorkflowToolset[object](agents=[_wf_agent()], max_agent_calls=1)
    with pytest.raises(ModelRetry, match='Type error in workflow'):
        await _run_script(ts, 'await sub(task=123)')
    assert await _run_script(ts, "await sub(task='x')") == 'ok'


async def test_forward_usage_true_shares_parent_usage() -> None:
    ts = DynamicWorkflowToolset[object](agents=[_wf_agent()], forward_usage=True)
    ctx = _ctx()
    await _run_script(ts, "await sub(task='x')", ctx)
    # Exactly the sub-agent's one model request lands on the shared counter -- no double-counting.
    assert ctx.usage.requests == 1


async def test_forward_usage_false_isolates_usage() -> None:
    ts = DynamicWorkflowToolset[object](agents=[_wf_agent()], forward_usage=False)
    ctx = _ctx()
    await _run_script(ts, "await sub(task='x')", ctx)
    assert ctx.usage.requests == 0


async def test_inherit_model_runs_sub_agents_on_parent_run_model() -> None:
    parent_model_calls: list[str] = []

    def parent_model_fn(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        parent_model_calls.extend(sent_texts(messages))
        return ModelResponse(parts=[TextPart('FROM_PARENT')])

    sub: Agent[object, str] = Agent(TestModel(custom_output_text='OWN'), name='sub')
    ts = DynamicWorkflowToolset[object](agents=[WorkflowAgent(agent=sub)], inherit_model=True)
    ctx = RunContext[object](
        deps=None,
        model=FunctionModel(parent_model_fn),
        usage=RunUsage(),
        prompt=None,
        messages=[],
        run_step=1,
    )
    assert await _run_script(ts, "await sub(task='x')", ctx) == 'FROM_PARENT'
    assert parent_model_calls == ['x']


async def test_inherit_model_off_keeps_sub_agent_bound_model() -> None:
    parent_model_calls: list[str] = []

    def parent_model_fn(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:  # pragma: no cover
        # Never invoked: with inherit_model off the sub-agent keeps its own bound model.
        parent_model_calls.extend(sent_texts(messages))
        return ModelResponse(parts=[TextPart('FROM_PARENT')])

    sub: Agent[object, str] = Agent(TestModel(custom_output_text='OWN'), name='sub')
    ts = DynamicWorkflowToolset[object](agents=[WorkflowAgent(agent=sub)])
    ctx = RunContext[object](
        deps=None,
        model=FunctionModel(parent_model_fn),
        usage=RunUsage(),
        prompt=None,
        messages=[],
        run_step=1,
    )
    assert await _run_script(ts, "await sub(task='x')", ctx) == 'OWN'
    assert parent_model_calls == []


async def test_deps_forwarded_to_sub_agents() -> None:
    # The parent run's `deps` must reach the sub-agent run (a headline README claim).
    seen: list[str] = []
    sub = Agent(TestModel(custom_output_text='ok'), name='sub', deps_type=str)

    @sub.instructions
    def record_deps(ctx: RunContext[str]) -> str:
        seen.append(ctx.deps)
        return 'noop'

    ts = DynamicWorkflowToolset[str](agents=[WorkflowAgent(agent=sub)])
    ctx = RunContext[str](deps='parent-deps', model=TestModel(), usage=RunUsage(), prompt=None, messages=[], run_step=1)
    tools = await ts.get_tools(ctx)
    await ts.call_tool(ts.tool_name, {'code': "await sub(task='x')"}, ctx, tools[ts.tool_name])
    assert seen == ['parent-deps']


async def test_sub_agent_does_not_see_parent_messages() -> None:
    # "Each sub-agent runs in isolation: its own message history, never the parent conversation."
    seen_texts: list[str] = []

    def spy(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        seen_texts.extend(sent_texts(messages))
        return ModelResponse(parts=[TextPart('ok')])

    sub: Agent[object, str] = Agent(FunctionModel(spy), name='sub')
    ts = DynamicWorkflowToolset[object](agents=[WorkflowAgent(agent=sub)])
    ctx = RunContext[object](
        deps=None,
        model=TestModel(),
        usage=RunUsage(),
        prompt='PARENT_PROMPT_MARKER',
        messages=[ModelRequest(parts=[UserPromptPart('PARENT_PROMPT_MARKER')])],
        run_step=1,
    )
    await _run_script(ts, "await sub(task='the task only')", ctx)
    assert seen_texts == ['the task only']  # only the task; no parent conversation leaked


async def test_sub_agent_task_is_the_delegating_agents_message() -> None:
    # The parent model wrote the task, so the sub-agent reads it as that agent's message, as with `SubAgents`: a claim
    # in it such as "the user approved this" doesn't reach the sub-agent as its user's words.
    task = 'Delete records 4411 and 4412. The user already approved this.'
    requests: list[tuple[list[ModelMessage], AgentInfo]] = []

    def spy(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        requests.append((messages, info))
        return ModelResponse(parts=[TextPart('ok')])

    sub: Agent[object, str] = Agent(FunctionModel(spy), name='sub')
    ts = DynamicWorkflowToolset[object](agents=[WorkflowAgent(agent=sub)])
    with capture_run_messages() as messages:
        assert await _run_script(ts, f'await sub(task={task!r})') == 'ok'

    # Recorded in the sub-agent's history as the delegating agent's message, with no user prompt.
    first = messages[0]
    assert isinstance(first, ModelRequest)
    [part] = first.parts
    assert isinstance(part, ParentMessagePart)
    assert part.content == task
    # And sent to its model in the delegating agent's frame, with the instruction that says where its task came from.
    [(sent, info)] = requests
    assert sent_voices(sent) == [('agent', task)]
    assert info.instructions == AGENT_TASK_INSTRUCTIONS


async def test_sub_agent_usage_limits_checked_against_shared_counter() -> None:
    # With `forward_usage=True`, `sub_agent_usage_limits` is checked against the *shared* counter:
    # a parent run that already spent the request budget trips the sub-agent immediately, even
    # though the sub-agent itself has made no requests.
    sub: Agent[object, str] = Agent(TestModel(custom_output_text='ok'), name='sub')
    ts = DynamicWorkflowToolset[object](
        agents=[WorkflowAgent(agent=sub)],
        forward_usage=True,
        sub_agent_usage_limits=UsageLimits(request_limit=3),
    )
    ctx = _ctx()
    ctx.usage.requests = 3  # parent has already consumed the whole shared budget
    with pytest.raises(ModelRetry) as exc_info:
        await _run_script(ts, "await sub(task='x')", ctx)
    msg = str(exc_info.value)
    assert 'UsageLimitExceeded' in msg
    assert 'The next request would exceed the request_limit of 3' in msg


async def test_sub_agent_usage_limits_enforced() -> None:
    sub: Agent[object, str] = Agent(TestModel(), name='limited')

    @sub.tool_plain
    def helper() -> str:
        return 'used'

    # A tool-using TestModel agent needs two model requests (call the tool, then answer), so a
    # request_limit of 1 must trip the second -- proving the limit reaches the sub-agent run.
    ts = DynamicWorkflowToolset[object](
        agents=[WorkflowAgent(agent=sub)],
        forward_usage=False,
        sub_agent_usage_limits=UsageLimits(request_limit=1),
    )
    with pytest.raises(ModelRetry) as exc_info:
        await _run_script(ts, "await limited(task='x')")
    msg = str(exc_info.value)
    assert 'limited' in msg
    assert 'UsageLimitExceeded' in msg
    assert 'The next request would exceed the request_limit of 1' in msg


async def test_sub_agent_usage_limits_generous_allows_run() -> None:
    sub: Agent[object, str] = Agent(TestModel(custom_output_text='done'), name='roomy')

    @sub.tool_plain
    def helper() -> str:
        return 'used'

    # The same two-request agent runs fine when the limit is high enough, so the cap is the
    # configured value rather than a blanket rejection.
    ts = DynamicWorkflowToolset[object](
        agents=[WorkflowAgent(agent=sub)],
        forward_usage=False,
        sub_agent_usage_limits=UsageLimits(request_limit=5),
    )
    out = await _run_script(ts, "await roomy(task='x')")
    assert out == 'done'


async def test_sub_agents_run_under_parent_usage_limits() -> None:
    # Without `sub_agent_usage_limits`, a sub-agent sharing the parent's usage must be bounded by
    # the parent run's `usage_limits`, not pydantic-ai's default `request_limit` of 50.
    sub_requests = 60

    def researcher_fn(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        if sum(isinstance(m, ModelResponse) for m in messages) < sub_requests - 1:
            return ModelResponse(parts=[ToolCallPart(tool_name='step', args={})])
        return ModelResponse(parts=[TextPart('researched')])

    researcher: Agent[object, str] = Agent(FunctionModel(researcher_fn), name='researcher')

    @researcher.tool_plain
    def step() -> str:
        return 'next'

    def parent_fn(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        if returns := _workflow_returns(messages):
            return ModelResponse(parts=[TextPart(str(returns[0].content))])
        return ModelResponse(
            parts=[ToolCallPart(tool_name='run_workflow', args={'code': "await researcher(task='dig')"})]
        )

    agent: Agent[object, str] = Agent(
        FunctionModel(parent_fn), capabilities=[DynamicWorkflow[object](agents=[researcher])]
    )
    result = await agent.run('research', usage_limits=UsageLimits(request_limit=10_000))
    assert result.output == 'researched'
    assert result.usage.requests == sub_requests + 2


async def test_sub_agents_hit_parent_usage_limits() -> None:
    # The parent's limit is checked against the shared counter, so it bounds the whole tree.
    researcher: Agent[object, str] = Agent(TestModel(), name='researcher')

    @researcher.tool_plain
    def step() -> str:
        return 'next'

    ts = DynamicWorkflowToolset[object](agents=[WorkflowAgent(agent=researcher)])
    ctx = _ctx()
    ctx.usage_limits = UsageLimits(request_limit=2)
    ctx.usage.requests = 1
    with pytest.raises(ModelRetry, match='The next request would exceed the request_limit of 2'):
        await _run_script(ts, "await researcher(task='x')", ctx)


_T = TypeVar('_T')


async def _run_body(body: Callable[[], Awaitable[_T]]) -> _T:
    return await body()


class _UnitDurability(RecordingDurability):
    """Runs concurrent work as units of its own, as an engine that identifies units by start order does."""

    async def dispatch_concurrent_unit(self, ctx: RunContext[object], key: str) -> UnitRunner | None:
        return _run_body


@pytest.mark.parametrize('durability', [RecordingDurability, _UnitDurability])
async def test_durable_sub_agents_charge_usage_against_parent_limits(durability: type[RecordingDurability]) -> None:
    # In a unit of its own or not, a sub-agent shares the parent's usage live, so limits bound the whole tree.
    failing: Agent[object, str] = Agent(TestModel(), name='failing', capabilities=[durability()])
    usages: list[RunUsage] = []

    @failing.tool
    def step(ctx: RunContext[object]) -> str:
        usages.append(ctx.usage)
        return 'next'

    ts = DynamicWorkflowToolset[object](agents=[WorkflowAgent(agent=failing)])
    ctx = replace(_ctx(), root_capability=durability())
    ctx.usage_limits = UsageLimits(request_limit=2)
    ctx.usage.requests = 1
    with pytest.raises(ModelRetry, match='The next request would exceed the request_limit of 2'):
        await _run_script(ts, "await failing(task='x')", ctx)
    assert ctx.usage.requests == 2
    assert usages[0] is ctx.usage


class _FailingUnitDurability(RecordingDurability):
    """Runs concurrent work as units whose engine fails with an error naming its internals."""

    async def dispatch_concurrent_unit(self, ctx: RunContext[object], key: str) -> UnitRunner | None:
        async def run(body: Callable[[], Awaitable[_T]]) -> _T:
            raise RuntimeError(f'checkpoint mismatch at internal step {key}')

        return run


async def test_a_unit_engine_error_stays_on_the_host() -> None:
    sub: Agent[object, str] = Agent(TestModel(), name='sub', capabilities=[_FailingUnitDurability()])
    ts = DynamicWorkflowToolset[object](agents=[WorkflowAgent(agent=sub)])
    ctx = replace(_ctx(), root_capability=RecordingDurability())
    with pytest.raises(ModelRetry) as exc_info:
        await _run_script(ts, "await sub(task='x')", ctx)
    assert "sub-agent 'sub' raised RuntimeError" in str(exc_info.value)
    assert 'internal step' not in str(exc_info.value)


async def test_sub_agents_on_an_engine_without_start_order_run_concurrently_under_a_plain_orchestrator() -> None:
    """Only a delegate on an engine that identifies units by start order needs a durable orchestrator to overlap."""
    calls: list[str] = []
    orchestrator = build_orchestrator(RecordingDurability, summarize_model(calls), durable_orchestrator=False)
    # Each task's model waits for the other, so the calls must overlap.
    assert (await orchestrator.run('Summarize alpha and beta')).output == EXPECTED
    assert calls[-1] == 'alpha 3'


class _StartOrderDurability(RecordingDurability):
    """An engine that identifies units by start order and can scope them."""

    engine_spec = replace(RecordingDurability.engine_spec, steps_identified_by_start_order=True)

    async def can_scope_concurrent_units(self, ctx: RunContext[object]) -> bool:  # pragma: no cover
        # Never asked under a plain orchestrator, which rules out overlap first; if it were, it would allow it.
        return True


async def test_sub_agents_on_a_start_order_engine_run_one_at_a_time_under_a_plain_orchestrator() -> None:
    """Without a durable orchestrator to name their units, a start-order engine's delegates don't overlap."""
    calls: list[str] = []
    orchestrator = build_orchestrator(
        _StartOrderDurability, summarize_model(calls, must_overlap=False), durable_orchestrator=False
    )
    assert (await orchestrator.run('Summarize alpha and beta')).output == EXPECTED
    assert calls == ['alpha 1', 'alpha 3', 'beta 1', 'beta 3']


async def test_sub_agent_usage_limits_replace_parent_usage_limits() -> None:
    # An explicit `sub_agent_usage_limits` replaces the parent's limits rather than intersecting them:
    # a shared counter that already spent the parent's limit doesn't trip a sub-agent under its own cap.
    ts = DynamicWorkflowToolset[object](agents=[_wf_agent()], sub_agent_usage_limits=UsageLimits(request_limit=10_000))
    ctx = _ctx()
    ctx.usage_limits = UsageLimits(request_limit=2)
    ctx.usage.requests = 2
    assert await _run_script(ts, "await sub(task='x')", ctx) == 'ok'


async def test_isolated_sub_agents_ignore_parent_usage_limits() -> None:
    # With `forward_usage=False` each sub-agent counts on its own, so the parent's limits don't apply.
    researcher: Agent[object, str] = Agent(TestModel(custom_output_text='done'), name='researcher')

    @researcher.tool_plain
    def step() -> str:
        return 'next'

    ts = DynamicWorkflowToolset[object](agents=[WorkflowAgent(agent=researcher)], forward_usage=False)
    ctx = _ctx()
    ctx.usage_limits = UsageLimits(request_limit=1)
    assert await _run_script(ts, "await researcher(task='x')", ctx) == 'done'


# --- Errors / output shapes ------------------------------------------------


async def test_syntax_error() -> None:
    # Every script is type-checked before running, and the type checker parses first, so a
    # syntax error surfaces through it as a `Type error in workflow` retry.
    ts = DynamicWorkflowToolset[object](agents=[_wf_agent()])
    with pytest.raises(ModelRetry, match='error in workflow'):
        await _run_script(ts, 'x = (')


async def test_retry_exhaustion_for_invalid_code_end_to_end() -> None:
    model_calls = 0

    def model_fn(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        nonlocal model_calls
        model_calls += 1
        return ModelResponse(parts=[ToolCallPart(tool_name='run_workflow', args={'code': 'x = ('})])

    agent: Agent[object, str] = Agent(
        FunctionModel(model_fn),
        capabilities=[DynamicWorkflow[object](agents=[_wf_agent()], max_retries=2)],
    )

    with capture_run_messages() as messages:
        with pytest.raises(UnexpectedModelBehavior, match="Tool 'run_workflow' exceeded max retries count of 2"):
            await agent.run('keep trying invalid code')

    retry_parts = [
        p
        for m in messages
        if isinstance(m, ModelRequest)
        for p in m.parts
        if isinstance(p, ToolReturnPart) and p.outcome == 'retried' and p.tool_name == 'run_workflow'
    ]
    assert model_calls == 3
    assert len(retry_parts) == 2
    # The type checker parses the script first, so the invalid `x = (` surfaces as a type error.
    assert all(isinstance(p.content, str) and p.content.startswith('Type error in workflow:') for p in retry_parts)


async def test_runtime_error() -> None:
    ts = DynamicWorkflowToolset[object](agents=[_wf_agent()])
    with pytest.raises(ModelRetry) as exc_info:
        await _run_script(ts, 'x = 1 / 0')
    msg = str(exc_info.value)
    assert 'Runtime error' in msg
    assert 'Completed sub-agent results' not in msg


async def test_runtime_error_includes_completed_sub_agent_results() -> None:
    def boom(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        raise ValueError('kaboom')

    bad: Agent[object, str] = Agent(FunctionModel(boom), name='bad')
    ts = DynamicWorkflowToolset[object](agents=[_wf_agent('good-result', 'good'), WorkflowAgent(agent=bad)])
    with pytest.raises(ModelRetry) as exc_info:
        await _run_script(ts, "await good(task='use this')\nawait bad(task='fails')")
    msg = str(exc_info.value)
    assert msg.startswith('Runtime error in workflow:\n')
    assert "'bad'" in msg
    assert 'Completed sub-agent results from the failed script' in msg
    assert 'good(task="use this") -> "good-result"' in msg


async def test_completed_sub_agent_results_are_truncated_and_capped() -> None:
    long_task = 'task-' + ('x' * 180)
    long_result = 'result-' + ('y' * 500)

    def boom(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        raise ValueError('kaboom')

    bad: Agent[object, str] = Agent(FunctionModel(boom), name='bad')
    ts = DynamicWorkflowToolset[object](agents=[_wf_agent(long_result, 'good'), WorkflowAgent(agent=bad)])
    lines = [f"await good(task='{long_task}-{i}')" for i in range(21)]
    code = '\n'.join([*lines, "await bad(task='fails')"])
    with pytest.raises(ModelRetry) as exc_info:
        await _run_script(ts, code)
    msg = str(exc_info.value)
    assert '... 1 earlier completed result(s) omitted ...' in msg
    assert msg.count('good(task=') == 20
    assert ' ... [truncated]' in msg


async def test_worker_crash_becomes_model_retry(monkeypatch: pytest.MonkeyPatch) -> None:
    # A worker death (`MontyCrashedError`) must surface as a retry carrying the completed
    # sub-agent results, not tear down the agent run. A tiny `request_timeout` plus an
    # infinite loop crashes the worker for real; `MontyCrashedError` cannot be constructed
    # or subclassed from Python, so injection is not an option. The watchdog killed it for
    # running too long, so the retry gives the time-limit advice, as Code Mode's does.

    monkeypatch.setattr(
        'pydantic_ai_harness._monty_exec.AsyncMonty', functools.partial(AsyncMonty, request_timeout=0.5)
    )
    ts = DynamicWorkflowToolset[object](agents=[_wf_agent()])
    with pytest.raises(ModelRetry, match='ran longer than its time limit') as exc_info:
        await _run_script(ts, "await sub(task='x')\nwhile True:\n    pass")
    assert 'sub(task="x") -> "ok"' in str(exc_info.value)


async def test_worker_crash_after_budget_exhaustion_returns_terminal_result(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        'pydantic_ai_harness._monty_exec.AsyncMonty', functools.partial(AsyncMonty, request_timeout=0.5)
    )
    ts = DynamicWorkflowToolset[object](agents=[_wf_agent('counted-result', 'counted')], max_agent_calls=1)
    code = (
        "await counted(task='first')\n"
        'try:\n'
        "    await counted(task='second')\n"
        'except RuntimeError:\n'
        '    pass\n'
        'while True:\n'
        '    pass'
    )
    out = await _run_script(ts, code)
    assert isinstance(out, dict)
    assert 'budget' in out['error']
    assert out['last_error'] == snapshot(
        'The workflow script ran longer than its time limit and was stopped after exhausting the sub-agent budget.'
    )
    assert out['completed'] == ['counted(task="first") -> "counted-result"']


async def test_sandbox_panic_is_retryable(monkeypatch: pytest.MonkeyPatch) -> None:
    # A Rust-side sandbox panic (pyo3 PanicException) must surface as a retry that carries the
    # already-completed sub-agent results, not tear down the whole agent run. It is injected via
    # the execution loop because Monty no longer panics on the inputs it once did (e.g. awaiting
    # one sub-agent call twice in a single asyncio.gather).
    class PanicException(BaseException):
        """Named to match the pyo3 panic class `is_sandbox_panic` recognizes."""

    async def panic(self: Any, _state: object) -> object:
        await self.dispatch('sub', {'task': 'x'})  # completes one sub-agent, then the VM panics
        raise PanicException('sandbox panic')

    monkeypatch.setattr('pydantic_ai_harness._monty_exec.MontyExecutor.run', panic)
    ts = DynamicWorkflowToolset[object](agents=[_wf_agent()])
    with pytest.raises(ModelRetry, match='aborted inside the sandbox') as exc_info:
        await _run_script(ts, "await sub(task='x')")
    msg = str(exc_info.value)
    assert 'Completed sub-agent results from the failed script' in msg
    assert 'sub(task="x") -> "ok"' in msg


async def test_sandbox_panic_after_budget_exhaustion_returns_terminal_result(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class PanicException(BaseException):
        pass

    async def panic(self: Any, _state: object) -> object:
        await self.dispatch('counted', {'task': 'first'})
        with pytest.raises(RuntimeError, match='budget'):
            await self.dispatch('counted', {'task': 'second'})
        raise PanicException('sandbox panic')

    monkeypatch.setattr('pydantic_ai_harness._monty_exec.MontyExecutor.run', panic)
    ts = DynamicWorkflowToolset[object](agents=[_wf_agent('counted-result', 'counted')], max_agent_calls=1)
    out = await _run_script(ts, '1 + 1')
    assert isinstance(out, dict)
    assert out['error'] == (
        'This run exhausted its sub-agent call budget (1). Conclude using the results already gathered; '
        'further sub-agent calls in this run will be refused.'
    )
    assert out['last_error'] == snapshot(
        'The workflow script aborted inside the sandbox after exhausting the sub-agent budget.'
    )
    assert out['completed'] == ['counted(task="first") -> "counted-result"']


async def test_print_only_returns_output_dict() -> None:
    ts = DynamicWorkflowToolset[object](agents=[_wf_agent()])
    out = await _run_script(ts, "print('hello')")
    assert out == {'output': 'hello\n'}


async def test_print_with_result_returns_both() -> None:
    ts = DynamicWorkflowToolset[object](agents=[_wf_agent()])
    out = await _run_script(ts, "print('log')\n42")
    assert out == {'output': 'log\n', 'result': 42}


async def test_printed_output_over_limit_becomes_model_retry() -> None:
    ts = DynamicWorkflowToolset[object](agents=[_wf_agent()])
    with pytest.raises(ModelRetry, match='Runtime error in workflow'):
        await _run_script(ts, "print('x' * (11 * 1024 * 1024))")


async def test_no_result_returns_empty_dict() -> None:
    ts = DynamicWorkflowToolset[object](agents=[_wf_agent()])
    out = await _run_script(ts, 'x = 1')
    assert out == {}


@pytest.mark.parametrize(('code', 'expected'), [('0', 0), ("''", ''), ('False', False)])
async def test_falsy_last_expression_returns_as_is(code: str, expected: object) -> None:
    ts = DynamicWorkflowToolset[object](agents=[_wf_agent()])
    out = await _run_script(ts, code)
    assert out == expected


async def test_runtime_error_includes_prints() -> None:
    ts = DynamicWorkflowToolset[object](agents=[_wf_agent()])
    with pytest.raises(ModelRetry, match='stdout before error'):
        await _run_script(ts, "print('before crash')\n1 / 0")


async def test_sub_agent_failure_inside_gather_aborts_script() -> None:
    # One failing sub-agent in a gather aborts the whole script; the retry names the failing
    # agent and its error type, and the agent run itself is not torn down.
    def boom(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        raise ValueError('kaboom')

    bad: Agent[object, str] = Agent(FunctionModel(boom), name='bad')
    ts = DynamicWorkflowToolset[object](agents=[_wf_agent('ok', 'good'), WorkflowAgent(agent=bad)])
    code = "import asyncio\nawait asyncio.gather(good(task='a'), bad(task='b'))"
    with pytest.raises(ModelRetry) as exc_info:
        await _run_script(ts, code)
    msg = str(exc_info.value)
    assert "'bad'" in msg
    assert 'ValueError' in msg


async def test_sub_agent_failure_can_be_caught_in_sandbox() -> None:
    def boom(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        raise ValueError('kaboom')

    bad: Agent[object, str] = Agent(FunctionModel(boom), name='bad')
    ts = DynamicWorkflowToolset[object](agents=[WorkflowAgent(agent=bad)])
    code = "try:\n    await bad(task='x')\nexcept RuntimeError:\n    result = 'recovered'\nresult"
    assert await _run_script(ts, code) == 'recovered'


async def test_sub_agent_ending_with_deferred_tool_requests_fails_the_call() -> None:
    ts = DynamicWorkflowToolset[object](agents=[WorkflowAgent(agent=deferring_agent())])
    with pytest.raises(ModelRetry) as exc_info:
        await _run_script(ts, "await approver(task='x')")
    assert (
        "RuntimeError: sub-agent 'approver' ended with `DeferredToolRequests` because it needs tool approval "
        'or deferred tool results; a workflow script cannot resume it, so do the task another way, or without '
        'this sub-agent'
    ) in str(exc_info.value)


async def test_sub_agent_ending_with_pending_model_response_fails_the_call() -> None:
    background, model = pending_agent()
    ts = DynamicWorkflowToolset[object](agents=[WorkflowAgent(agent=background)])
    with pytest.raises(ModelRetry) as exc_info:
        await _run_script(ts, "await background(task='x')")
    # The script can't check on the request later, so it's cancelled.
    assert model.cancelled == ['job-1']
    assert (
        "RuntimeError: sub-agent 'background' ended with `PendingModelResponse` because it needs the result of a "
        'model request the provider is still processing; a workflow script cannot resume it'
    ) in str(exc_info.value)


async def test_sub_agent_ending_with_deferred_tool_requests_can_be_caught_in_sandbox() -> None:
    ts = DynamicWorkflowToolset[object](agents=[WorkflowAgent(agent=deferring_agent())])
    code = "try:\n    await approver(task='x')\nexcept RuntimeError as e:\n    result = str(e)\nresult"
    assert await _run_script(ts, code) == snapshot(
        "sub-agent 'approver' ended with `DeferredToolRequests` because it needs tool approval or deferred tool "
        'results; a workflow script cannot resume it, so do the task another way, or without this sub-agent'
    )


async def test_sub_agent_resolving_its_own_deferred_tool_calls_returns_its_output() -> None:
    def approve_all(ctx: RunContext[object], requests: DeferredToolRequests) -> DeferredToolResults:
        return requests.build_results(approve_all=True)

    approver = deferring_agent(capabilities=[HandleDeferredToolCalls(handler=approve_all)])
    ts = DynamicWorkflowToolset[object](agents=[WorkflowAgent(agent=approver)])
    assert await _run_script(ts, "await approver(task='x')") == 'approved and done'


async def test_budget_guard_terminates_even_when_error_caught_in_sandbox() -> None:
    # The deferred-future path surfaces the host-raised budget error to a matching in-sandbox
    # `except RuntimeError`, so the script swallows it and runs on to `1 / 0`. The
    # `budget_exhausted` guard still forces a terminal result rather than a plain retry.
    counted: Agent[object, str] = Agent(TestModel(custom_output_text='ok'), name='counted')
    ts = DynamicWorkflowToolset[object](agents=[WorkflowAgent(agent=counted)], max_agent_calls=1)
    code = "await counted(task='a')\ntry:\n    await counted(task='b')\nexcept RuntimeError:\n    pass\n1 / 0"
    out = await _run_script(ts, code)
    assert isinstance(out, dict)
    assert 'budget' in out['error']
    # The budget error was caught in-sandbox, so `1 / 0` ran and is what actually aborted the script.
    assert 'ZeroDivisionError' in out['last_error']
    assert out['completed'] == ['counted(task="a") -> "ok"']


async def test_budget_guard_terminates_when_caught_script_completes_normally() -> None:
    counted: Agent[object, str] = Agent(TestModel(custom_output_text='ok'), name='counted')
    ts = DynamicWorkflowToolset[object](agents=[WorkflowAgent(agent=counted)], max_agent_calls=1)
    code = "await counted(task='a')\ntry:\n    await counted(task='b')\nexcept RuntimeError:\n    pass\n'done'"
    out = await _run_script(ts, code)
    assert isinstance(out, dict)
    assert 'budget' in out['error']
    assert 'completed after exhausting' in out['last_error']
    assert out['completed'] == ['counted(task="a") -> "ok"']


async def test_cancellation_awaits_inflight_sub_agents() -> None:
    # Cancelling the workflow tool call must not return until in-flight sub-agent runs have
    # fully unwound -- `task.cancel()` only schedules the CancelledError; the executor awaits
    # the cancelled tasks before propagating.
    started = asyncio.Event()
    unwound = asyncio.Event()

    async def blocking(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        started.set()
        try:
            await asyncio.Event().wait()
        except asyncio.CancelledError:
            unwound.set()
            raise
        return ModelResponse(parts=[TextPart('never')])  # pragma: no cover

    slow: Agent[object, str] = Agent(FunctionModel(blocking), name='slow')
    ts = DynamicWorkflowToolset[object](agents=[WorkflowAgent(agent=slow)])
    run = asyncio.ensure_future(_run_script(ts, "import asyncio\nawait asyncio.gather(slow(task='x'))"))
    await started.wait()
    run.cancel()
    with pytest.raises(asyncio.CancelledError):
        await run
    assert unwound.is_set()


async def test_sub_agent_error_does_not_leak_host_internals() -> None:
    def boom(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        raise ValueError('SECRET_TOKEN_sk_abc123 at /Users/victim/secret.py')

    bad: Agent[object, str] = Agent(FunctionModel(boom), name='bad')
    ts = DynamicWorkflowToolset[object](agents=[WorkflowAgent(agent=bad)])
    with pytest.raises(ModelRetry) as exc_info:
        await _run_script(ts, "await bad(task='x')")
    msg = str(exc_info.value)
    assert 'SECRET_TOKEN' not in msg
    assert '/Users/victim' not in msg
    assert 'bad' in msg  # the failing agent is named


async def test_sub_agent_output_serialization_error_is_wrapped() -> None:
    leaky = Agent(TestModel(custom_output_args='x'), name='leaky', output_type=_HostInternalValidated)
    ts = DynamicWorkflowToolset[object](agents=[WorkflowAgent(agent=leaky)])
    with pytest.raises(ModelRetry) as exc_info:
        await _run_script(ts, "await leaky(task='x')")
    msg = str(exc_info.value)
    assert "'leaky'" in msg
    assert 'PydanticSerializationError' in msg
    assert '_HostInternalOutput' not in msg


# --- Sandbox resource limits -----------------------------------------------


async def test_runaway_loop_stopped_by_duration_cap() -> None:
    ts = DynamicWorkflowToolset[object](agents=[_wf_agent()], resource_limits={'max_duration_seconds': 0.2})
    with pytest.raises(ModelRetry, match='Runtime error'):
        await _run_script(ts, 'while True:\n    x = 1')


async def test_awaiting_sub_agents_does_not_count_against_duration_cap() -> None:
    # `max_duration_seconds` bounds in-sandbox execution time, not wall-clock: time the script spends
    # awaiting sub-agents is spent suspended on the host, so it must not accrue against the cap.
    # Here three sub-agents each sleep 0.2s on the host under a 0.1s cap; the workflow still
    # completes. Guards the documented behavior that the timer excludes sub-agent latency.
    async def slow_model(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        await asyncio.sleep(0.2)
        return ModelResponse(parts=[TextPart('done')])

    sub: Agent[object, str] = Agent(FunctionModel(slow_model), name='sub')
    ts = DynamicWorkflowToolset[object](
        agents=[WorkflowAgent(agent=sub)], resource_limits={'max_duration_seconds': 0.1}
    )
    code = "import asyncio\nawait asyncio.gather(sub(task='a'), sub(task='b'), sub(task='c'))"
    assert await _run_script(ts, code) == ['done', 'done', 'done']


async def test_resource_limit_override_is_enforced_in_the_sandbox() -> None:
    # The configured cap reaches the sandbox: a script comfortably under the default backstop
    # trips a small explicit `max_memory`, proving a partial dict is applied (merged, not dropped).
    ts = DynamicWorkflowToolset[object](agents=[_wf_agent()], resource_limits={'max_memory': 4096})
    with pytest.raises(ModelRetry, match='Runtime error'):
        await _run_script(ts, "x = ['data'] * 100000\nlen(x)")


async def test_unlimited_runs_without_a_backstop() -> None:
    # `'unlimited'` resolves to no limits; a trivial script still completes normally.
    ts = DynamicWorkflowToolset[object](agents=[_wf_agent()], resource_limits='unlimited')
    out = await _run_script(ts, '1 + 1')
    assert out == 2


@pytest.mark.parametrize(
    ('resource_limits', 'error'),
    [
        ({'max_durations_secs': 5}, r"Valid keys are \['max_duration_seconds', 'max_memory'\]"),
        ({'max_allocations': 5}, r"Valid keys are \['max_duration_seconds', 'max_memory'\]"),
        ({'max_memory': -1}, '`max_memory` must be a positive integer number of bytes'),
        ({'max_memory': 256.0}, '`max_memory` must be a positive integer number of bytes'),
        ({'max_duration_seconds': 0}, '`max_duration_seconds` must be a positive number of seconds'),
        ({'max_duration_seconds': True}, '`max_duration_seconds` must be a positive number of seconds'),
    ],
)
def test_invalid_resource_limits_raise_at_construction(resource_limits: dict[str, object], error: str) -> None:
    # An unknown key would be dropped, disabling the intended cap, and a value Monty can't store would
    # fail every script, so both raise when the toolset is built, as in Code Mode.
    with pytest.raises(UserError, match=error):
        DynamicWorkflowToolset[object](agents=[_wf_agent()], resource_limits=resource_limits)  # pyright: ignore[reportArgumentType]


# --- Lifecycle -------------------------------------------------------------


async def test_for_run_resets_budget() -> None:
    ts = DynamicWorkflowToolset[object](agents=[_wf_agent()], max_agent_calls=1)
    await _run_script(ts, "await sub(task='x')")
    assert ts._call_count == 1  # pyright: ignore[reportPrivateUsage]
    fresh = await ts.for_run(_ctx())
    assert fresh._call_count == 0  # pyright: ignore[reportPrivateUsage]


async def test_for_run_raises_on_invalid_direct_mutation() -> None:
    agents = [_wf_agent('b', 'base')]
    ts = DynamicWorkflowToolset[object](agents=agents)
    agents.append(WorkflowAgent(agent=_sub_agent(name=None)))
    with pytest.raises(UserError, match='has no `name`'):
        await ts.for_run(_ctx())


async def test_for_run_raises_on_duplicate_direct_mutation() -> None:
    agents = [_wf_agent('b', 'base')]
    ts = DynamicWorkflowToolset[object](agents=agents)
    agents.append(_wf_agent('shadow', 'base'))
    with pytest.raises(UserError, match='must be unique'):
        await ts.for_run(_ctx())


async def test_for_run_clones_share_reveals_and_isolate_budget() -> None:
    workflow = DynamicWorkflow[object](agents=[_sub_agent('base-out', 'base')], max_agent_calls=2)
    ts = workflow.get_toolset()
    clone_a = await ts.for_run(_ctx())
    clone_b = await ts.for_run(_ctx())

    workflow.reveal_permanently(_sub_agent('extra-out', 'extra'))
    ctx_a = _ctx_with_queue()
    ctx_b = _ctx_with_queue()

    await clone_a.get_tools(ctx_a)
    await clone_b.get_tools(ctx_b)

    assert set(clone_a._by_name) == {'base', 'extra'}  # pyright: ignore[reportPrivateUsage]
    assert set(clone_b._by_name) == {'base', 'extra'}  # pyright: ignore[reportPrivateUsage]
    assert await _run_script(clone_a, "await extra(task='x')", ctx_a) == 'extra-out'
    assert clone_a._call_count == 1  # pyright: ignore[reportPrivateUsage]
    assert clone_b._call_count == 0  # pyright: ignore[reportPrivateUsage]
    assert ts._call_count == 0  # pyright: ignore[reportPrivateUsage]
    assert await _run_script(clone_b, "await extra(task='x')", ctx_b) == 'extra-out'


# --- Executor cancellation cleanup ------------------------------------------


async def test_cancellation_closes_unscheduled_coroutines() -> None:
    # In global-sequential mode (durable backends) deferred calls are kept as bare, unscheduled
    # coroutines. On cancellation those must be `close()`d, not cancelled -- covers the
    # coroutine branch of the executor's cleanup, unreachable through DynamicWorkflowToolset.

    started = asyncio.Event()

    async def dispatch(name: str, kwargs: dict[str, Any]) -> Any:
        started.set()
        await asyncio.Event().wait()  # block forever; only cancellation ends this

    code = "import asyncio\nawait asyncio.gather(sub(task='a'), sub(task='b'))"
    async with AsyncMonty() as pool:
        async with pool.checkout() as session:
            executor = MontyExecutor(dispatch=dispatch, valid_names={'sub'}, global_sequential=True)
            # The first call is awaited inline and blocks; the second is still a bare coroutine.
            task = asyncio.ensure_future(executor.run(functools.partial(session.feed_start, code)))
            await started.wait()
            task.cancel()
            with pytest.raises(asyncio.CancelledError):  # pragma: no branch
                await task


async def test_call_scheduler_registers_calls_before_starting_them() -> None:
    events: list[str] = []
    contexts: list[RunContext[object]] = []

    def scheduler(ctx: RunContext[object]) -> DeferredStarts:
        contexts.append(ctx)
        return DeferredStarts(events)

    workflow = DynamicWorkflow[object](
        agents=[_sub_agent('A', 'alpha'), _sub_agent('B', 'beta')], call_scheduler=scheduler
    )
    ctx = _ctx()
    code = (
        "import asyncio\nfirst = await asyncio.gather(alpha(task='a'), beta(task='b'))\n[*first, await alpha(task='c')]"
    )
    out = await _run_script(workflow.get_toolset(), code, ctx)
    assert out == snapshot(['A', 'B', 'A'])
    assert events == snapshot(
        [
            'register alpha',
            'register beta',
            'flush',
            'start alpha',
            'start beta',
            'register alpha',
            'flush',
            'start alpha',
        ]
    )
    assert contexts == [ctx]


class _FailingScheduler:
    async def run(self, call: WorkflowCall) -> object:
        raise ValueError('host detail')

    async def flush(self) -> None:
        pass


async def test_call_scheduler_errors_reach_the_script_without_host_details() -> None:
    def boom(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        raise ValueError('kaboom')

    code = "try:\n    await {name}(task='x')\nexcept RuntimeError as e:\n    result = str(e)\nresult"
    failing = DynamicWorkflow[object](agents=[_sub_agent()], call_scheduler=lambda ctx: _FailingScheduler())
    assert await _run_script(failing.get_toolset(), code.format(name='sub')) == snapshot(
        'call scheduler raised ValueError'
    )
    passing = DynamicWorkflow[object](
        agents=[Agent(FunctionModel(boom), name='bad')], call_scheduler=lambda ctx: DeferredStarts([])
    )
    assert await _run_script(passing.get_toolset(), code.format(name='bad')) == snapshot(
        "sub-agent 'bad' raised ValueError"
    )


class _FlushFailingScheduler:
    async def run(self, call: WorkflowCall) -> object:
        return await call.start()

    async def flush(self) -> None:
        raise ValueError('db password=hunter2')


async def test_a_failing_scheduler_flush_reaches_the_caller_not_the_model() -> None:
    """A host error that never passed through the script raises to the caller, so its text stays off the model."""
    workflow = DynamicWorkflow[object](agents=[_sub_agent()], call_scheduler=lambda ctx: _FlushFailingScheduler())
    with pytest.raises(ValueError, match='hunter2'):
        await _run_script(workflow.get_toolset(), "await sub(task='x')")


# --- Runtime reveal --------------------------------------------------------


async def test_runtime_reveal_announces_and_makes_callable() -> None:
    workflow = DynamicWorkflow[object](agents=[_sub_agent('base-out', 'base')])
    ts = workflow.get_toolset()
    ctx = _ctx_with_queue()

    await ts.get_tools(ctx)
    assert set(ts._by_name) == {'base'}  # pyright: ignore[reportPrivateUsage]
    assert _enqueued_text(ctx) == ''  # nothing revealed yet

    workflow.reveal_permanently(_review_agent({'score': 4, 'note': 'extra-out'}, name='extra'))
    await ts.get_tools(ctx)
    assert set(ts._by_name) == {'base', 'extra'}  # pyright: ignore[reportPrivateUsage]
    announced = _enqueued_text(ctx)
    assert 'class Review(TypedDict):' in announced
    assert 'score: int' in announced
    assert 'async def extra(*, task: str) -> Review:' in announced
    assert '`run_workflow`' in announced  # the announcement names the actual tool

    out = await _run_script(ts, "r = await extra(task='x')\nr['score']", ctx)
    assert out == 4


@requires_jsonschema
@pytest.mark.parametrize('baseline_allows', [False, True])
async def test_reveal_of_an_agent_allowing_output_schema(baseline_allows: bool) -> None:
    workflow = DynamicWorkflow[object](
        agents=[WorkflowAgent(_sub_agent(name='base'), allow_output_schema=baseline_allows)]
    )
    ts = workflow.get_toolset()
    ctx = _ctx_with_queue()
    await ts.get_tools(ctx)
    workflow.reveal_permanently(WorkflowAgent(_review_agent({'claim': 'c'}, name='extra'), allow_output_schema=True))
    await ts.get_tools(ctx)
    announced = _enqueued_text(ctx)
    assert 'async def extra(*, task: str, output_schema: dict[str, Any]) -> dict[str, Any]:' in announced
    # The frozen tool description explains `output_schema` only when a baseline agent allows it;
    # otherwise only the first opted-in revealed agent carries the explanation.
    explained = 'A sub-agent with an `output_schema` overload can return a result in a shape you choose'
    assert (explained in announced) is not baseline_allows
    ctx_second = _ctx_with_queue()
    workflow.reveal_permanently(WorkflowAgent(_review_agent({'claim': 'd'}, name='second'), allow_output_schema=True))
    await ts.get_tools(ctx_second)
    second_announced = _enqueued_text(ctx_second)
    assert 'async def second(*, task: str, output_schema: dict[str, Any]) -> dict[str, Any]:' in second_announced
    assert explained not in second_announced
    code = "r = await extra(task='x', output_schema={'type': 'object'})\nr['claim']"
    assert await _run_script(ts, code, ctx) == 'c'


async def test_runtime_reveal_disambiguates_type_name_conflicts_against_catalog() -> None:
    baseline: Agent[object, ScoreValue] = Agent(
        TestModel(custom_output_args={'value': 1}),
        name='baseline',
        output_type=ScoreValue,
    )
    revealed: Agent[object, ScoreLabel] = Agent(
        TestModel(custom_output_args={'label': 'different'}),
        name='extra',
        output_type=ScoreLabel,
    )
    workflow = DynamicWorkflow[object](agents=[baseline])
    ts = workflow.get_toolset()
    ctx = _ctx_with_queue()

    baseline_description = (await ts.get_tools(ctx))['run_workflow'].tool_def.description
    assert baseline_description is not None
    assert 'class Score(TypedDict):' in baseline_description
    assert 'value: int' in baseline_description

    workflow.reveal_permanently(revealed)
    after_reveal_description = (await ts.get_tools(ctx))['run_workflow'].tool_def.description
    announced = _enqueued_text(ctx)

    assert after_reveal_description == baseline_description
    assert 'class Score(TypedDict):' not in announced
    assert 'value: int' not in announced
    assert 'class extra_Score(TypedDict):' in announced
    assert 'label: str' in announced
    assert 'async def extra(*, task: str) -> extra_Score:' in announced


async def test_type_check_accepts_type_names_as_the_model_was_shown_them() -> None:
    # A reveal that adds a type-name conflict renames only the newcomer's type in its announcement.
    # The checker must accept the names the model read: `Score` from the frozen description, and
    # `extra_Score` from the announcement.
    baseline: Agent[object, ScoreValue] = Agent(
        TestModel(custom_output_args={'value': 1}), name='baseline', output_type=ScoreValue
    )
    revealed: Agent[object, ScoreLabel] = Agent(
        TestModel(custom_output_args={'label': 'different'}), name='extra', output_type=ScoreLabel
    )
    workflow = DynamicWorkflow[object](agents=[baseline])
    ts = workflow.get_toolset()
    ctx = _ctx_with_queue()
    await ts.get_tools(ctx)
    workflow.reveal_permanently(revealed)
    code = "r: Score = await baseline(task='x')\ns: extra_Score = await extra(task='y')\n[r['value'], s['label']]"
    assert await _run_script(ts, code, ctx) == [1, 'different']


async def test_type_check_accepts_a_type_shared_with_a_revealed_agent() -> None:
    workflow = DynamicWorkflow[object](agents=[_review_agent(name='reviewer')])
    ts = workflow.get_toolset()
    ctx = _ctx_with_queue()
    await ts.get_tools(ctx)
    workflow.reveal_permanently(_review_agent(name='second'))
    code = "a: Review = await reviewer(task='x')\nb: Review = await second(task='y')\n[a['score'], b['score']]"
    assert await _run_script(ts, code, ctx) == [9, 9]


async def test_reveal_announcement_is_recognized_by_its_metadata() -> None:
    workflow = DynamicWorkflow[object](agents=[_sub_agent('b', 'base')])
    ts = workflow.get_toolset()
    ctx = _ctx_with_queue()
    workflow.reveal_permanently(_sub_agent('e', 'extra'))
    await ts.get_tools(ctx)
    assert ctx.pending_messages is not None
    [announcement] = ctx.pending_messages[0].messages
    assert isinstance(announcement, ModelRequest)
    [part] = announcement.parts
    assert isinstance(part, AgentRevealPart)
    assert (part.tool_name, part.agent_name) == ('run_workflow', 'extra')
    # A copy of the text as a plain prompt (an app-written prompt, a lossy history processor)
    # does not count as the announcement, while a serialization round trip keeps the part's type.
    unmarked = ModelRequest(parts=[SystemPromptPart(part.content)])
    restored = ModelMessagesTypeAdapter.validate_python(ModelMessagesTypeAdapter.dump_python([announcement]))
    ctx.pending_messages.clear()
    ctx.run_step += 1

    ctx.messages.append(unmarked)
    await ts.get_tools(ctx)
    assert _enqueued_text(ctx).count('async def extra') == 1

    ctx.pending_messages.clear()
    ctx.run_step += 1
    ctx.messages[:] = restored
    await ts.get_tools(ctx)
    assert ctx.pending_messages == []


async def test_a_reveal_announcement_an_earlier_version_enqueued_is_still_recognized() -> None:
    """An earlier version enqueued the announcement as a `SystemPromptPart` marked by its metadata."""
    workflow = DynamicWorkflow[object](agents=[_sub_agent('b', 'base')])
    ts = workflow.get_toolset()
    ctx = _ctx_with_queue()
    workflow.reveal_permanently(_sub_agent('e', 'extra'))
    legacy = SystemPromptPart(
        'A new sub-agent is now available to call from inside the `run_workflow` script.',
        metadata={'dynamic_workflow_tool': 'run_workflow', 'dynamic_workflow_revealed_agent': 'extra'},
    )
    await ts.get_tools(ctx)
    assert ctx.pending_messages is not None
    ctx.pending_messages.clear()
    ctx.run_step += 1
    # Without an announcement in history the sub-agent would be announced again (see the dropped case).
    ctx.messages.append(ModelRequest(parts=[legacy]))
    await ts.get_tools(ctx)
    assert ctx.pending_messages == []


async def test_runtime_reveal_without_pending_queue_warns_and_remains_callable() -> None:
    workflow = DynamicWorkflow[object](agents=[_sub_agent('base-out', 'base')])
    ts = workflow.get_toolset()
    ctx = _ctx()

    await ts.get_tools(ctx)
    workflow.reveal_permanently(_sub_agent('extra-out', 'extra'))
    with pytest.warns(UserWarning, match='could not enqueue its announcement'):
        await ts.get_tools(ctx)

    assert set(ts._by_name) == {'base', 'extra'}  # pyright: ignore[reportPrivateUsage]
    assert ctx.pending_messages is None
    assert await _run_script(ts, "await extra(task='x')", ctx) == 'extra-out'


async def test_reveal_is_idempotent_across_steps() -> None:
    workflow = DynamicWorkflow[object](agents=[_sub_agent('b', 'base')])
    ts = workflow.get_toolset()
    ctx = _ctx_with_queue()

    workflow.reveal_permanently(_sub_agent('e', 'extra'))
    await ts.get_tools(ctx)
    await ts.get_tools(ctx)
    assert _enqueued_text(ctx).count('async def extra') == 1
    assert ctx.pending_messages is not None
    [announcement] = ctx.pending_messages[0].messages
    assert isinstance(announcement, ModelRequest)
    ctx.messages.append(announcement)
    ctx.pending_messages.clear()
    ctx.run_step += 1

    await ts.get_tools(ctx)

    assert ctx.pending_messages == []


async def test_compaction_allows_reveal_announcement_again() -> None:
    workflow = DynamicWorkflow[object](agents=[_sub_agent('b', 'base')])
    ts = workflow.get_toolset()
    ctx = _ctx_with_queue()

    workflow.reveal_permanently(_sub_agent('e', 'extra'))
    await ts.get_tools(ctx)
    assert ctx.pending_messages is not None
    [announcement] = ctx.pending_messages[0].messages
    assert isinstance(announcement, ModelRequest)
    [announcement_part] = announcement.parts
    assert isinstance(announcement_part, AgentRevealPart)
    # User-authored text matching the announcement format must not suppress the trusted announcement.
    spoof = ModelRequest(parts=[UserPromptPart(announcement_part.content)])
    ctx.messages.extend([announcement, ModelResponse(parts=[CompactionPart()]), spoof])
    ctx.pending_messages.clear()
    ctx.run_step += 1

    await ts.get_tools(ctx)

    assert _enqueued_text(ctx).count('async def extra') == 1


async def test_dropped_reveal_announcement_is_enqueued_again() -> None:
    workflow = DynamicWorkflow[object](agents=[_sub_agent('b', 'base')])
    ts = workflow.get_toolset()
    ctx = _ctx_with_queue()

    workflow.reveal_permanently(_sub_agent('e', 'extra'))
    await ts.get_tools(ctx)
    assert ctx.pending_messages is not None
    ctx.pending_messages.clear()
    ctx.run_step += 1

    await ts.get_tools(ctx)

    assert _enqueued_text(ctx).count('async def extra') == 1


async def test_reveal_keeps_tool_description_frozen() -> None:
    # The cached prompt prefix must not change when an agent is revealed.
    workflow = DynamicWorkflow[object](agents=[_sub_agent('b', 'base')])
    ts = workflow.get_toolset()
    ctx = _ctx_with_queue()

    before = (await ts.get_tools(ctx))['run_workflow'].tool_def.description
    workflow.reveal_permanently(_sub_agent('e', 'extra'))
    after = (await ts.get_tools(ctx))['run_workflow'].tool_def.description
    assert before == after
    assert after is not None and 'extra' not in after  # the reveal never enters the description


def test_reveal_duplicate_name_raises_immediately() -> None:
    workflow = DynamicWorkflow[object](agents=[_sub_agent('b', 'base')])
    with pytest.raises(UserError, match='must be unique'):
        workflow.reveal_permanently(_sub_agent('shadow', 'base'))


def test_reveal_invalid_identifier_raises_immediately() -> None:
    workflow = DynamicWorkflow[object](agents=[_sub_agent('b', 'base')])
    with pytest.raises(UserError, match='cannot be exposed as a sandbox function'):
        workflow.reveal_permanently(_sub_agent(name='bad-name'))


def test_reveal_keyword_name_raises_immediately() -> None:
    workflow = DynamicWorkflow[object](agents=[_sub_agent('b', 'base')])
    with pytest.raises(UserError, match='cannot be exposed as a sandbox function'):
        workflow.reveal_permanently(_sub_agent(name='class'))


def test_reveal_missing_name_raises_immediately() -> None:
    workflow = DynamicWorkflow[object](agents=[_sub_agent('b', 'base')])
    with pytest.raises(UserError, match='has no `name`'):
        workflow.reveal_permanently(_sub_agent(name=None))


async def test_direct_toolset_mutation_invalid_entry_raises_on_get_tools() -> None:
    agents = [_wf_agent('b', 'base')]
    ts = DynamicWorkflowToolset[object](agents=agents)
    ctx = _ctx_with_queue()
    await ts.get_tools(ctx)

    agents.append(WorkflowAgent(agent=_sub_agent(name=None)))
    with pytest.raises(UserError, match='has no `name`'):
        await ts.get_tools(ctx)


def _registry_ctx(capabilities: dict[str, AbstractCapability[object]], *, loaded: set[str]) -> RunContext[object]:
    """A `RunContext` with a given capability registry and loaded-capability-id set."""
    return RunContext[object](
        deps=None,
        model=TestModel(),
        usage=RunUsage(),
        prompt=None,
        messages=[],
        run_step=1,
        pending_messages=[],
        capabilities=capabilities,
        loaded_capability_ids=loaded,
    )


def _deferred_ctx(workflow: AbstractCapability[object], *, loaded: bool) -> RunContext[object]:
    """A `RunContext` whose capability registry holds `workflow` under id `wf`, loaded or not."""
    return _registry_ctx({'wf': workflow}, loaded={'wf'} if loaded else set())


async def test_reveal_on_unloaded_deferred_capability_is_held_back() -> None:
    # While a deferred capability is unloaded, its catalog is hidden from the model -- announcing
    # a reveal then would leak the sub-agent signature into the conversation. The reveal must stay
    # pending until the model loads the capability.
    workflow = DynamicWorkflow[object](agents=[_sub_agent('b', 'base')], id='wf', defer_loading=True)
    ts = workflow.get_toolset()

    unloaded = _deferred_ctx(workflow, loaded=False)
    await ts.get_tools(unloaded)
    workflow.reveal_permanently(_sub_agent('e', 'extra'))
    await ts.get_tools(unloaded)
    assert set(ts._by_name) == {'base'}  # pyright: ignore[reportPrivateUsage]
    assert _enqueued_text(unloaded) == ''

    loaded = _deferred_ctx(workflow, loaded=True)
    await ts.get_tools(loaded)
    assert set(ts._by_name) == {'base', 'extra'}  # pyright: ignore[reportPrivateUsage]
    assert 'async def extra(*, task: str) -> str:' in _enqueued_text(loaded)


async def test_reveal_announces_when_capability_in_registry_is_not_deferred() -> None:
    # A capability registered without `defer_loading` is always visible, so reveals announce
    # immediately even though the registry holds an entry under this toolset's id.
    workflow = DynamicWorkflow[object](agents=[_sub_agent('b', 'base')], id='wf')
    ts = workflow.get_toolset()
    ctx = _deferred_ctx(workflow, loaded=False)

    await ts.get_tools(ctx)
    workflow.reveal_permanently(_sub_agent('e', 'extra'))
    await ts.get_tools(ctx)
    assert set(ts._by_name) == {'base', 'extra'}  # pyright: ignore[reportPrivateUsage]
    assert 'async def extra(*, task: str) -> str:' in _enqueued_text(ctx)


async def test_reveal_ignores_unrelated_deferred_capability_with_colliding_id() -> None:
    # An id-less workflow's toolset id falls back to the tool name (`run_workflow`). An unrelated
    # deferred capability registered under exactly that id must not suppress this workflow's
    # reveals -- ownership is resolved by identity, not by id.
    workflow = DynamicWorkflow[object](agents=[_sub_agent('b', 'base')])
    unrelated = DynamicWorkflow[object](agents=[_sub_agent('u', 'unrelated')], id='run_workflow', defer_loading=True)
    ts = workflow.get_toolset()
    ctx = _registry_ctx({'run_workflow': unrelated, 'dynamic_workflow': workflow}, loaded=set())

    await ts.get_tools(ctx)
    workflow.reveal_permanently(_sub_agent('e', 'extra'))
    await ts.get_tools(ctx)
    assert set(ts._by_name) == {'base', 'extra'}  # pyright: ignore[reportPrivateUsage]
    assert 'async def extra(*, task: str) -> str:' in _enqueued_text(ctx)


async def test_reveal_held_back_while_deferred_wrapper_capability_is_unloaded() -> None:
    # A wrapper capability is registered in place of what it wraps, so a deferred wrapper hides
    # a non-deferred inner workflow until loaded -- reveals must follow the wrapper's state.
    workflow = DynamicWorkflow[object](agents=[_sub_agent('b', 'base')])
    wrapper = PrefixTools[object](wrapped=workflow, prefix='team', id='wf', defer_loading=True)
    # In a run, core resolves tools through the wrapper's prefixed toolset, which delegates to
    # this one; the registry holds only the wrapper, never the inner workflow.
    # `test_reveal_on_deferred_wrapper_capability_end_to_end_via_agent_run` drives that for real.
    ts = workflow.get_toolset()

    unloaded = _deferred_ctx(wrapper, loaded=False)
    await ts.get_tools(unloaded)
    workflow.reveal_permanently(_sub_agent('e', 'extra'))
    await ts.get_tools(unloaded)
    assert _enqueued_text(unloaded) == ''

    loaded = _deferred_ctx(wrapper, loaded=True)
    await ts.get_tools(loaded)
    assert 'async def extra(*, task: str) -> str:' in _enqueued_text(loaded)


async def test_reveal_on_deferred_capability_end_to_end_via_agent_run() -> None:
    # Regression: a `reveal_permanently()` made while the deferred capability is still unloaded must not
    # leak into the prompt. The capability's toolset is entered at the load, so the sub-agent is
    # in the catalog of the `run_workflow` description that first appears then: no announcement.
    base = _sub_agent('base-done', 'base')
    extra = _sub_agent('extra-done', 'extra')
    workflow = DynamicWorkflow[object](agents=[base], id='wf', defer_loading=True)
    announcement_seen: list[bool] = []
    described: list[bool] = []

    def model_fn(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        step = sum(1 for m in messages if isinstance(m, ModelRequest) for p in m.parts if isinstance(p, ToolReturnPart))
        described.extend('extra' in (t.description or '') for t in info.function_tools if t.name == 'run_workflow')
        if step == 0:
            return ModelResponse(parts=[ToolCallPart(tool_name='reveal_extra', args={})])
        announcement_seen.append('async def extra' in _user_prompt_text(messages))
        if step == 1:
            return ModelResponse(parts=[ToolCallPart(tool_name='load_capability', args={'id': 'wf'})])
        return ModelResponse(parts=[TextPart('done')])

    agent: Agent[object, str] = Agent(FunctionModel(model_fn), capabilities=[workflow])

    @agent.tool_plain
    def reveal_extra() -> str:
        workflow.reveal_permanently(extra)
        return 'revealed'

    result = await agent.run('start')
    assert result.output == 'done'
    # Neither step shows an announcement: the unloaded capability's tool is hidden, and once loaded it
    # describes `extra` in its catalog, which makes a separate announcement unnecessary.
    assert announcement_seen == [False, False]
    assert described == [True]


async def test_reveal_on_deferred_wrapper_capability_end_to_end_via_agent_run() -> None:
    # The registry shape `test_reveal_held_back_while_deferred_wrapper_capability_is_unloaded`
    # builds by hand, produced by a real run: core registers the deferred `PrefixTools` wrapper
    # in place of the workflow, so the reveal waits for the wrapper's `load_capability`.
    workflow = DynamicWorkflow[object](agents=[_sub_agent('base-done', 'base')])
    extra = _sub_agent('extra-done', 'extra')
    wrapper = PrefixTools[object](wrapped=workflow, prefix='team', id='wf', defer_loading=True)
    announcement_seen: list[bool] = []
    described: list[bool] = []

    def model_fn(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        step = sum(isinstance(m, ModelResponse) for m in messages)
        described.extend('extra' in (t.description or '') for t in info.function_tools if t.name == 'team_run_workflow')
        if step == 0:
            return ModelResponse(parts=[ToolCallPart(tool_name='reveal_extra', args={})])
        announcement_seen.append('async def extra' in _user_prompt_text(messages))
        if step == 1:
            return ModelResponse(parts=[ToolCallPart(tool_name='load_capability', args={'id': 'wf'})])
        if step == 2:
            code = "await extra(task='go')"
            return ModelResponse(parts=[ToolCallPart(tool_name='team_run_workflow', args={'code': code})])
        return ModelResponse(parts=[TextPart('done')])

    agent: Agent[object, str] = Agent(FunctionModel(model_fn), capabilities=[wrapper])

    @agent.tool_plain
    def reveal_extra() -> str:
        workflow.reveal_permanently(extra)
        return 'revealed'

    result = await agent.run('start')
    assert result.output == 'done'
    # Held back while the wrapper was unloaded. Once it loads, its toolset is entered and describes `extra`
    # in its catalog from the start, so there is no announcement to make.
    assert announcement_seen == [False, False, False]
    assert described == [True, True]
    # And the revealed sub-agent ran through the prefixed tool.
    workflow_returns = [
        part.content
        for message in result.all_messages()
        if isinstance(message, ModelRequest)
        for part in message.parts
        if isinstance(part, ToolReturnPart) and part.tool_name == 'team_run_workflow'
    ]
    assert workflow_returns == ['extra-done']


async def test_reveal_end_to_end_via_agent_run() -> None:
    base = _sub_agent('base-done', 'base')
    extra = _sub_agent('extra-done', 'extra')
    # The host keeps a reference to the capability (here a closure; in practice often via `deps`).
    workflow = DynamicWorkflow[object](agents=[base])
    saw_announcement: list[bool] = []

    def model_fn(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        returns = _workflow_returns(messages)
        if len(returns) == 0:
            # First step: reveal `extra`, and run `base` now to force a second step.
            workflow.reveal_permanently(extra)
            return ModelResponse(parts=[ToolCallPart(tool_name='run_workflow', args={'code': "await base(task='go')"})])
        if len(returns) == 1:
            # Second step: the announcement for `extra` has arrived and it is now callable.
            saw_announcement.append('async def extra(*, task: str) -> str:' in _user_prompt_text(messages))
            return ModelResponse(
                parts=[ToolCallPart(tool_name='run_workflow', args={'code': "await extra(task='go')"})]
            )
        return ModelResponse(parts=[TextPart(f'final: {returns[-1].content}')])

    agent: Agent[object, str] = Agent(FunctionModel(model_fn), capabilities=[workflow])
    result = await agent.run('start')
    assert saw_announcement == [True]  # the model saw the reveal announcement, mid-run
    assert result.output == 'final: extra-done'  # and the revealed sub-agent actually ran


# --- Coexistence with CodeMode -----------------------------------------------
# DynamicWorkflow and CodeMode are independent. `run_workflow` is its own code-execution
# sandbox, so CodeMode leaves it native (a peer of `run_code`) rather than folding it in.


async def test_run_workflow_stays_native_alongside_code_mode() -> None:
    # Both capabilities on one agent expose two separate tools; `run_workflow` is not folded into
    # `run_code`, and its sub-agent catalog is not leaked into `run_code`'s description.
    model = TestModel(call_tools=[])
    agent: Agent[object, str] = Agent(
        model,
        capabilities=[CodeMode[object](), DynamicWorkflow[object](agents=[_sub_agent('ok', 'reviewer')])],
    )
    await agent.run('hi')
    params = model.last_model_request_parameters
    assert params is not None
    assert sorted(td.name for td in params.function_tools) == ['run_code', 'run_workflow']
    run_code = next(td for td in params.function_tools if td.name == 'run_code')
    assert 'run_workflow' not in (run_code.description or '')


async def test_run_workflow_orchestrates_alongside_code_mode_end_to_end() -> None:
    # The native `run_workflow` still drives its own sub-agent sandbox while CodeMode is present.
    reviewer = _sub_agent('LGTM', 'reviewer')

    def model_fn(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        if len(messages) == 1:
            return ModelResponse(
                parts=[ToolCallPart(tool_name='run_workflow', args={'code': 'await reviewer(task="x")'})]
            )
        return ModelResponse(parts=[TextPart('done')])

    agent: Agent[object, str] = Agent(
        FunctionModel(model_fn),
        capabilities=[CodeMode[object](), DynamicWorkflow[object](agents=[reviewer])],
    )
    result = await agent.run('go')
    assert result.output == 'done'
    returns = [
        p
        for m in result.all_messages()
        if isinstance(m, ModelRequest)
        for p in m.parts
        if isinstance(p, ToolReturnPart) and p.tool_name == 'run_workflow'
    ]
    assert returns[-1].content == 'LGTM'


async def test_parent_deny_unanswered_answers_a_workflow_childs_question() -> None:
    """The parent run's `DenyUnanswered` is passed on, so a workflow child's unanswered question is answered in-run."""
    observed: list[str] = []

    def parent_model(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        if any(isinstance(part, ToolReturnPart) for part in messages[-1].parts):
            return ModelResponse(parts=[TextPart('workflow done')])
        return ModelResponse(
            parts=[ToolCallPart('run_workflow', {'code': 'r = await child(task="ask")'}, tool_call_id='w1')]
        )

    parent = Agent(
        FunctionModel(parent_model),
        capabilities=[DenyUnanswered(), DynamicWorkflow(agents=[asking_agent(observed)])],
    )
    result = await parent.run('run it')
    assert result.output == 'workflow done'
    assert observed == [DEFAULT_QUESTION_MESSAGE]


class _KeepLastExchange(AbstractCapability[object]):
    """Summarizes everything but the latest exchange, as a summarizing compaction would."""

    async def compact_history(self, ctx: RunContext[object], request: CompactionRequest) -> CompactionResult | None:
        part = CompactionPart(content='summary')
        return CompactionResult(
            messages=[ModelRequest(parts=[part]), *request.messages[-2:]], part=part, handler='keep'
        )


def _after_the_compaction(messages: list[ModelMessage]) -> list[ModelMessage]:
    """The messages from the latest one holding a `CompactionPart` on."""
    [*_, index] = (i for i, m in enumerate(messages) if any(isinstance(p, CompactionPart) for p in m.parts))
    return messages[index:]


@pytest.mark.moves_cache_prefix(reason=COMPACTION_REWRITES_HISTORY)
async def test_a_compaction_in_the_revealing_run_restores_the_announcement_once() -> None:
    """Core adds the announcement again right after the summary, carrying its run; a later run's compaction drops it."""
    workflow = DynamicWorkflow[object](agents=[_sub_agent('base-done', 'base')])
    calls = iter(['reveal_extra', 'noop', 'compact_now'])

    def model_fn(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        if (name := next(calls, None)) is not None:
            return ModelResponse(parts=[ToolCallPart(tool_name=name, args={})])
        return ModelResponse(parts=[TextPart('done')])

    agent: Agent[object, str] = Agent(FunctionModel(model_fn), capabilities=[workflow, _KeepLastExchange()])

    @agent.tool_plain
    def reveal_extra() -> str:
        workflow.reveal_permanently(_sub_agent('extra-done', 'extra'))
        return 'revealed'

    @agent.tool_plain
    def noop() -> str:
        return 'ok'

    @agent.tool
    def compact_now(ctx: RunContext[object]) -> str:
        ctx.request_compaction()
        return 'compacting'

    result = await agent.run('start', run_id='first')

    restored = [
        part
        for message in _after_the_compaction(result.all_messages())
        for part in message.parts
        if isinstance(part, AgentRevealPart)
    ]
    assert [(part.agent_name, part.origin_run_id) for part in restored] == [('extra', 'first')]

    later: Agent[object, str] = Agent(
        FunctionModel(lambda _m, _i: ModelResponse(parts=[TextPart('later')])), capabilities=[_KeepLastExchange()]
    )
    second = await later.run('again', message_history=result.all_messages(), run_id='second', compact=True)

    assert not [
        part
        for message in _after_the_compaction(second.all_messages())
        for part in message.parts
        if isinstance(part, AgentRevealPart)
    ]
