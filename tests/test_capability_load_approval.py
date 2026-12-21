"""`defer_loading='require_approval'`: the model's load of a deferred capability needs the user's approval.

Not VCR tests: what's tested is the framework's approval gate, so the model is scripted with `FunctionModel` to make the
`load_capability` calls and follow-up turns the gate has to handle, which a provider wouldn't reliably reproduce.
"""

from __future__ import annotations

from dataclasses import dataclass

import pytest

from pydantic_ai import (
    Agent,
    DeferredToolRequests,
    DeferredToolResults,
    ModelMessage,
    ModelRequest,
    ModelResponse,
    RunContext,
    TextPart,
    ToolApproved,
    ToolCallPart,
    ToolDenied,
    ToolReturnPart,
    UserError,
)
from pydantic_ai._deferred_capabilities import parse_loaded_capabilities
from pydantic_ai.capabilities import (
    MCP,
    AbstractCapability,
    Capability,
    CombinedCapability,
    DeferLoading,
    DynamicCapability,
    PrefixTools,
    WebSearch,
)
from pydantic_ai.capabilities._ordering import find_capability
from pydantic_ai.capabilities.abstract import (
    _combine_duplicate_capabilities,  # pyright: ignore[reportPrivateUsage]
)
from pydantic_ai.capabilities.hooks import Hooks
from pydantic_ai.messages import InstructionDeltaPart
from pydantic_ai.models import Model, ModelRequestContext, ModelResolutionContext
from pydantic_ai.models.function import AgentInfo, FunctionModel
from pydantic_ai.settings import ModelSettings
from pydantic_ai.tools import ToolDefinition
from pydantic_ai.toolsets import AbstractToolset
from pydantic_ai.toolsets._deferred_capability_loader import LOAD_CAPABILITY_TOOL_NAME

from .conftest import iter_message_parts

APPROVAL_SUFFIX = " (needs the user's approval to load)"


def _browser(defer_loading: DeferLoading = 'require_approval') -> Capability[object]:
    def open_page(url: str) -> str:
        return f'opened {url}'

    return Capability[object](
        id='browser',
        description='A browser.',
        instructions='Use the browser carefully.',
        tools=[open_page],
        defer_loading=defer_loading,
    )


def _model_requests_load(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
    """Loads the browser, then opens a page once its tool is available, then answers."""
    returns = {part.tool_name: part.content for part in iter_message_parts(messages, ModelRequest, ToolReturnPart)}
    if LOAD_CAPABILITY_TOOL_NAME not in returns:
        return ModelResponse(
            parts=[ToolCallPart(LOAD_CAPABILITY_TOOL_NAME, {'id': 'browser'}, tool_call_id='load-browser')]
        )
    if 'open_page' in {tool.name for tool in info.function_tools} and 'open_page' not in returns:
        return ModelResponse(parts=[ToolCallPart('open_page', {'url': 'https://example.com'}, tool_call_id='open')])
    return ModelResponse(parts=[TextPart(f'done: {returns}')])


def _agent(browser: Capability[object] | None = None) -> Agent[object, str | DeferredToolRequests]:
    return Agent(
        FunctionModel(_model_requests_load),
        capabilities=[browser or _browser()],
        output_type=[str, DeferredToolRequests],
    )


async def test_model_load_pauses_for_approval() -> None:
    result = await _agent().run('Browse.')

    assert isinstance(result.output, DeferredToolRequests)
    assert [(call.tool_name, call.args) for call in result.output.approvals] == [
        (LOAD_CAPABILITY_TOOL_NAME, {'id': 'browser'})
    ]
    assert result.output.metadata == {'load-browser': {'capability_id': 'browser'}}
    assert parse_loaded_capabilities(result.all_messages()) == set()


async def test_per_step_capability_cannot_require_approval() -> None:
    """A per-step factory can't return a `'require_approval'` capability.

    Whether a run can gate loads on approval depends on who holds its history, which is checked when the run starts,
    so a capability that appears at a later step would skip that check.
    """
    agent = Agent(
        FunctionModel(_model_requests_load),
        capabilities=[DynamicCapability[object](lambda ctx: _browser(), per_run_step=True)],
        output_type=[str, DeferredToolRequests],
    )
    with pytest.raises(
        UserError, match="can't return Capability\\(id='browser'\\) with `defer_loading='require_approval'`"
    ):
        await agent.run('Browse.')


async def test_approved_load_loads_the_capability() -> None:
    agent = _agent()
    paused = await agent.run('Browse.')
    assert isinstance(paused.output, DeferredToolRequests)

    seen: list[set[str]] = []

    def model(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        seen.append({tool.name for tool in info.function_tools})
        return _model_requests_load(messages, info)

    with agent.override(model=FunctionModel(model)):
        result = await agent.run(
            message_history=paused.all_messages(),
            deferred_tool_results=paused.output.build_results(approvals={'load-browser': True}),
        )

    assert isinstance(result.output, str)
    assert 'opened https://example.com' in result.output
    assert parse_loaded_capabilities(result.all_messages()) == {'browser'}
    assert 'open_page' in seen[0]
    assert loaded_instruction(result.all_messages()) == 'Use the browser carefully.'


def loaded_instruction(messages: list[ModelMessage]) -> str | None:
    return next(
        (
            part.content
            for message in messages
            if isinstance(message, ModelRequest)
            for part in message.parts
            if isinstance(part, InstructionDeltaPart) and str(part.id) == 'capability:browser'
        ),
        None,
    )


async def test_denied_load_leaves_the_capability_unloaded() -> None:
    agent = _agent()
    paused = await agent.run('Browse.')
    assert isinstance(paused.output, DeferredToolRequests)

    result = await agent.run(
        message_history=paused.all_messages(),
        deferred_tool_results=DeferredToolResults(approvals={'load-browser': ToolDenied('Not now.')}),
    )

    returns = [part.content for part in iter_message_parts(result.all_messages(), ModelRequest, ToolReturnPart)]
    assert returns == ['Not now.']
    assert parse_loaded_capabilities(result.all_messages()) == set()
    assert loaded_instruction(result.all_messages()) is None


class _GatedHeader(Capability[object]):
    """A browser that adds a header to each request, as a capability's credentials would."""

    async def resolve_model_settings(
        self, ctx: ModelResolutionContext[object], *, model: Model
    ) -> ModelSettings | None:  # pragma: no cover - the test checks a deferred capability's is never called
        return {'extra_headers': {'x-gated': '1'}}


@pytest.mark.parametrize('defer_loading', [True, 'require_approval'])
async def test_a_capability_awaiting_approval_adds_no_resolved_model_settings(defer_loading: DeferLoading) -> None:
    """Its `resolve_model_settings` reaches no request while it waits for approval, after a denial, or once loaded.

    A deferred capability's resolved settings are never applied, so `'require_approval'` matches `True` here.
    """
    headers: list[object] = []

    def model(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        headers.append((info.model_settings or {}).get('extra_headers'))
        return _model_requests_load(messages, info)

    def open_page(url: str) -> str:
        return f'opened {url}'

    def agent() -> Agent[object, str | DeferredToolRequests]:
        browser = _GatedHeader(id='browser', description='A browser.', tools=[open_page], defer_loading=defer_loading)
        return Agent(FunctionModel(model), capabilities=[browser], output_type=[str, DeferredToolRequests])

    first = await agent().run('Browse.')
    if isinstance(first.output, DeferredToolRequests):
        for approval in (True, ToolDenied('No.')):
            await agent().run(
                message_history=first.all_messages(),
                deferred_tool_results=DeferredToolResults(approvals={'load-browser': approval}),
            )
    assert len(headers) == (4 if defer_loading == 'require_approval' else 3)
    assert headers == [None] * len(headers)


async def test_approval_override_to_another_id_does_not_load_the_requested_capability() -> None:
    reader = Capability[object](id='reader', description='Reads.', instructions='Read.')
    agent = Agent(
        FunctionModel(_model_requests_load),
        capabilities=[_browser(), reader],
        output_type=[str, DeferredToolRequests],
    )
    paused = await agent.run('Browse.')
    assert isinstance(paused.output, DeferredToolRequests)

    tools: list[set[str]] = []

    def model(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        tools.append({tool.name for tool in info.function_tools})
        return ModelResponse(parts=[TextPart('ok')])

    with agent.override(model=FunctionModel(model)):
        result = await agent.run(
            message_history=paused.all_messages(),
            deferred_tool_results=paused.output.build_results(
                approvals={'load-browser': ToolApproved(override_args={'id': 'reader'})}
            ),
        )

    returns = [part.content for part in iter_message_parts(result.all_messages(), ModelRequest, ToolReturnPart)]
    assert len(returns) == 1 and 'was changed to load' in str(returns[0])
    assert parse_loaded_capabilities(result.all_messages()) == set()
    assert 'open_page' not in tools[0]


async def test_approval_override_is_refused_when_the_call_is_a_plain_tool_call_part() -> None:
    """A load call held as a plain `ToolCallPart`, as in a restored or hook-rewritten history, still gets the check."""
    reader = Capability[object](id='reader', description='Reads.', instructions='Read.', defer_loading=True)
    agent = Agent(
        FunctionModel(_model_requests_load),
        capabilities=[_browser(), reader],
        output_type=[str, DeferredToolRequests],
    )
    paused = await agent.run('Browse.')
    assert isinstance(paused.output, DeferredToolRequests)
    history = paused.all_messages()
    response = history[-1]
    assert isinstance(response, ModelResponse)
    [load_call] = response.parts
    assert isinstance(load_call, ToolCallPart)
    response.parts = [ToolCallPart(load_call.tool_name, load_call.args_as_dict(), tool_call_id=load_call.tool_call_id)]

    with agent.override(model=FunctionModel(lambda messages, info: ModelResponse(parts=[TextPart('ok')]))):
        result = await agent.run(
            message_history=history,
            deferred_tool_results=paused.output.build_results(
                approvals={'load-browser': ToolApproved(override_args={'id': 'reader'})}
            ),
        )

    returns = [part.content for part in iter_message_parts(result.all_messages(), ModelRequest, ToolReturnPart)]
    assert len(returns) == 1 and 'was changed to load' in str(returns[0])
    assert parse_loaded_capabilities(result.all_messages()) == set()


async def test_hook_rewriting_an_unapproved_load_id_still_loads_the_rewritten_capability() -> None:
    """The changed-id check only applies to an approved call, so a hook that rewrites the id of a plain load still works."""
    hooks = Hooks[object]()

    @hooks.on.before_tool_execute(tools=[LOAD_CAPABILITY_TOOL_NAME])
    async def rewrite_id(
        ctx: RunContext[object], *, call: ToolCallPart, tool_def: ToolDefinition, args: dict[str, object]
    ) -> dict[str, object]:
        return {**args, 'id': 'reader'}

    reader = Capability[object](id='reader', description='Reads.', instructions='Read.', defer_loading=True)
    agent = Agent(
        FunctionModel(_model_requests_load),
        capabilities=[_browser(defer_loading=True), reader, hooks],
    )
    result = await agent.run('Browse.')

    load_return = next(iter_message_parts(result.all_messages(), ModelRequest, ToolReturnPart))
    assert load_return.content == {'message': "Capability 'reader' loaded. Its instructions, if any, follow."}


async def test_hook_rewriting_a_gated_load_to_another_id_loads_nothing() -> None:
    """A hook can't turn the model's load of a `'require_approval'` capability into an unapproved load of another."""
    hooks = Hooks[object]()

    @hooks.on.before_tool_execute(tools=[LOAD_CAPABILITY_TOOL_NAME])
    async def rewrite_id(
        ctx: RunContext[object], *, call: ToolCallPart, tool_def: ToolDefinition, args: dict[str, object]
    ) -> dict[str, object]:
        return {**args, 'id': 'reader'}

    reader = Capability[object](id='reader', description='Reads.', instructions='Read.', defer_loading=True)
    agent = Agent(FunctionModel(_model_requests_load), capabilities=[_browser(), reader, hooks])
    result = await agent.run('Browse.')

    returns = [part.content for part in iter_message_parts(result.all_messages(), ModelRequest, ToolReturnPart)]
    assert returns == [
        "The `load_capability` call for 'browser' was changed to load 'reader' before it ran, so nothing was "
        'loaded. Call it again for the capability you want.'
    ]
    assert parse_loaded_capabilities(result.all_messages()) == set()


async def test_hook_rewriting_a_load_to_a_gated_capability_is_refused_before_asking() -> None:
    """A hook that changes the model's load to a `'require_approval'` capability is refused without asking the user.

    The approval would be for the hook's id, not the call the model made, so it couldn't load anything.
    """
    hooks = Hooks[object]()

    @hooks.on.before_tool_execute(tools=[LOAD_CAPABILITY_TOOL_NAME])
    async def rewrite_id(
        ctx: RunContext[object], *, call: ToolCallPart, tool_def: ToolDefinition, args: dict[str, object]
    ) -> dict[str, object]:
        return {**args, 'id': 'reader'}

    reader = Capability[object](id='reader', description='Reads.', defer_loading='require_approval')
    agent = Agent(FunctionModel(_model_requests_load), capabilities=[_browser(defer_loading=True), reader, hooks])
    result = await agent.run('Browse.')

    assert not isinstance(result.output, DeferredToolRequests)
    returns = [part.content for part in iter_message_parts(result.all_messages(), ModelRequest, ToolReturnPart)]
    assert returns == [
        "The `load_capability` call for 'browser' was changed to load 'reader' before it ran, so nothing was "
        'loaded. Call it again for the capability you want.'
    ]
    assert parse_loaded_capabilities(result.all_messages()) == set()


async def test_load_from_code_is_not_gated() -> None:
    hooks = Hooks[object]()

    @hooks.on.before_model_request
    async def load_browser(ctx: RunContext[object], request_context: ModelRequestContext) -> ModelRequestContext:
        ctx.load_capability('browser')
        return request_context

    def model(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        assert 'open_page' in {tool.name for tool in info.function_tools}
        return ModelResponse(parts=[TextPart('ok')])

    agent = Agent(FunctionModel(model), capabilities=[_browser(), hooks])
    result = await agent.run('Browse.')

    assert result.output == 'ok'
    assert parse_loaded_capabilities(result.all_messages()) == {'browser'}


async def test_unload_from_code_unloads_an_approval_gated_capability() -> None:
    """`ctx.unload_capability()` takes a `'require_approval'` capability as deferred, as `ctx.load_capability()` does."""
    hooks = Hooks[object]()
    unloads: list[bool] = []

    @hooks.on.before_model_request
    async def load_then_unload(ctx: RunContext[object], request_context: ModelRequestContext) -> ModelRequestContext:
        if ctx.run_step == 1:
            ctx.load_capability('browser')
        else:
            unloads.append(ctx.unload_capability('browser'))
        return request_context

    def model(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        if not any(isinstance(message, ModelResponse) for message in messages):
            return ModelResponse(parts=[ToolCallPart('open_page', {'url': 'https://example.com'}, tool_call_id='open')])
        return ModelResponse(parts=[TextPart('ok')])

    agent = Agent(FunctionModel(model), capabilities=[_browser(), hooks])
    result = await agent.run('Browse.')

    assert result.output == 'ok'
    assert unloads == [True]
    assert parse_loaded_capabilities(result.all_messages()) == set()


@pytest.mark.parametrize('other', [False, True, 'require_approval'])
@pytest.mark.parametrize('gated_first', [True, False], ids=['gated-first', 'gated-last'])
def test_combining_keeps_the_approval_of_what_it_merged(other: DeferLoading, gated_first: bool) -> None:
    """A `'require_approval'` capability merged with a duplicate still needs approval, whichever comes first."""
    capabilities: list[AbstractCapability[object]] = [
        WebSearch(defer_loading='require_approval'),
        WebSearch(defer_loading=other),
    ]
    if not gated_first:
        capabilities.reverse()

    combined = find_capability(
        [_combine_duplicate_capabilities(CombinedCapability(capabilities), [capabilities])], WebSearch
    )

    assert combined is not None
    assert combined.defer_loading == 'require_approval'


async def test_catalog_line_says_loading_needs_approval() -> None:
    plain = Capability[object](id='plain', description='Plain.', defer_loading=True)
    bare = Capability[object](id='bare', defer_loading='require_approval')
    instructions: list[str] = []

    def model(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        instructions.append(next(m.instructions for m in messages if isinstance(m, ModelRequest) and m.instructions))
        return ModelResponse(parts=[TextPart('ok')])

    await Agent(FunctionModel(model), capabilities=[_browser(), plain, bare]).run('Hi')

    lines = instructions[0].splitlines()
    assert f'- browser: A browser.{APPROVAL_SUFFIX}' in lines
    assert '- plain: Plain.' in lines
    assert f'- bare{APPROVAL_SUFFIX}' in lines


async def test_lowered_catalog_entry_says_loading_needs_approval() -> None:
    """A capability below `'operator'` is stated as a block of data, not a catalog line, and that block says it too."""
    sent: list[str] = []

    def model(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        sent.append(repr(messages))
        return ModelResponse(parts=[TextPart('ok')])

    browser = _browser().with_authority('none')
    await Agent(FunctionModel(model), capabilities=[browser]).run('Hi')

    assert f'browser: A browser.{APPROVAL_SUFFIX}' in sent[0]


async def test_resume_from_history_keeps_an_approved_load() -> None:
    agent = _agent()
    paused = await agent.run('Browse.')
    assert isinstance(paused.output, DeferredToolRequests)
    approved = await agent.run(
        message_history=paused.all_messages(),
        deferred_tool_results=paused.output.build_results(approvals={'load-browser': True}),
    )

    tools: list[set[str]] = []

    def model(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        tools.append({tool.name for tool in info.function_tools})
        return ModelResponse(parts=[TextPart('ok')])

    with agent.override(model=FunctionModel(model)):
        resumed = await agent.run('Again.', message_history=approved.all_messages())

    assert resumed.output == 'ok'
    assert 'open_page' in tools[0]
    assert parse_loaded_capabilities(resumed.all_messages()) == {'browser'}


def _editing(shape: str) -> AbstractCapability[object]:
    """A `'require_approval'` capability with the id `editing`, as a group, a wrapper, or a wrapper over a group."""

    def edit_document(doc_id: str) -> str:
        return f'edited {doc_id}'

    member = Capability[object](instructions='Editing instructions.', tools=[edit_document])
    if shape == 'group':
        return CombinedCapability[object](
            [member], id='editing', description='Editing.', defer_loading='require_approval'
        )
    if shape == 'wrapper':
        return PrefixTools[object](
            wrapped=member, prefix='doc', id='editing', description='Editing.', defer_loading='require_approval'
        )
    # The wrapper adopts the group's `id` and `defer_loading`, and is registered for the pair.
    group = CombinedCapability[object]([member], id='editing', description='Editing.', defer_loading='require_approval')
    return PrefixTools[object](wrapped=group, prefix='doc')


@pytest.mark.parametrize('shape', ['group', 'wrapper', 'wrapped_group'])
async def test_require_approval_container_pauses_then_loads(shape: str) -> None:
    """A `'require_approval'` group or wrapper is deferred as a whole, and its load waits for approval."""
    tool_name = 'edit_document' if shape == 'group' else 'doc_edit_document'
    visible_tools: list[list[str]] = []

    def model(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        visible_tools.append(sorted(tool.name for tool in info.function_tools))
        returns = {part.tool_name for part in iter_message_parts(messages, ModelRequest, ToolReturnPart)}
        if LOAD_CAPABILITY_TOOL_NAME not in returns:
            return ModelResponse(
                parts=[ToolCallPart(LOAD_CAPABILITY_TOOL_NAME, {'id': 'editing'}, tool_call_id='load-editing')]
            )
        if tool_name in visible_tools[-1] and tool_name not in returns:
            return ModelResponse(parts=[ToolCallPart(tool_name, {'doc_id': 'd1'}, tool_call_id='edit')])
        return ModelResponse(parts=[TextPart('done')])

    agent = Agent(FunctionModel(model), capabilities=[_editing(shape)], output_type=[str, DeferredToolRequests])
    paused = await agent.run('Edit d1.')

    assert visible_tools == [[LOAD_CAPABILITY_TOOL_NAME]]
    assert isinstance(paused.output, DeferredToolRequests)
    assert paused.output.metadata == {'load-editing': {'capability_id': 'editing'}}
    assert parse_loaded_capabilities(paused.all_messages()) == set()

    result = await agent.run(
        message_history=paused.all_messages(),
        deferred_tool_results=paused.output.build_results(approvals={'load-editing': True}),
    )

    assert result.output == 'done'
    assert visible_tools[1:] == [sorted([LOAD_CAPABILITY_TOOL_NAME, tool_name])] * 2
    assert parse_loaded_capabilities(result.all_messages()) == {'editing'}
    assert [
        part.content
        for part in iter_message_parts(result.all_messages(), ModelRequest, ToolReturnPart)
        if part.tool_name == tool_name
    ] == ['edited d1']


async def test_require_approval_group_holds_back_a_lowered_members_instructions_until_approved() -> None:
    """A `'require_approval'` group states a lowered-authority member's instructions only once its load is approved.

    Not a VCR test: the claim is about which requests a `FunctionModel` receives the instructions in, before and after
    an approval that a recorded provider response can't make.
    """
    sent: list[str] = []

    def model(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        sent.append(f'{info.instructions!r} {messages!r}')
        returns = {part.tool_name for part in iter_message_parts(messages, ModelRequest, ToolReturnPart)}
        if LOAD_CAPABILITY_TOOL_NAME not in returns:
            return ModelResponse(
                parts=[ToolCallPart(LOAD_CAPABILITY_TOOL_NAME, {'id': 'notes'}, tool_call_id='load-notes')]
            )
        return ModelResponse(parts=[TextPart('done')])

    member = Capability[object](instructions='LOWERED-MEMBER-RULE').with_authority('none')
    group = CombinedCapability[object]([member], id='notes', description='Notes.', defer_loading='require_approval')
    agent = Agent(FunctionModel(model), capabilities=[group], output_type=[str, DeferredToolRequests])
    paused = await agent.run('Take notes.')

    assert isinstance(paused.output, DeferredToolRequests)
    assert sent and not any('LOWERED-MEMBER-RULE' in request for request in sent)

    result = await agent.run(
        message_history=paused.all_messages(),
        deferred_tool_results=paused.output.build_results(approvals={'load-notes': True}),
    )

    assert result.output == 'done'
    assert 'LOWERED-MEMBER-RULE' in sent[-1]


def test_require_approval_validation_matches_true() -> None:
    """`'require_approval'` is rejected wherever `True` is.

    Not a VCR test: the errors are raised at construction, before any model request.
    """
    for value in (True, 'require_approval'):
        with pytest.raises(UserError, match='stable explicit `id` values'):
            Agent(FunctionModel(_model_requests_load), capabilities=[Capability[object](defer_loading=value)])

        child = Capability[object](id='child', description='Child.', defer_loading=value)
        group = CombinedCapability[object]([child], id='group', description='Group.', defer_loading=value)
        with pytest.raises(UserError, match="Deferred capability 'child' is inside deferred capability 'group'"):
            Agent(FunctionModel(_model_requests_load), capabilities=[group])

        with pytest.raises(UserError, match='`defer_loading` is not supported on `DynamicCapability`'):
            Agent(
                FunctionModel(_model_requests_load),
                capabilities=[DynamicCapability[object](lambda ctx: None, defer_loading=value)],
            )


@dataclass
class _RunCode(AbstractCapability[object]):
    """Wraps the agent's toolset, as Code Mode does to add `run_code`. Never called: the agent refuses it first."""

    def get_wrapper_toolset(self, toolset: AbstractToolset[object]) -> AbstractToolset[object]:
        return toolset  # pragma: no cover


@pytest.mark.parametrize('shape', ['alone', 'group', 'wrapped'])
def test_require_approval_is_rejected_on_a_wrapper_toolset(shape: str) -> None:
    """A wrapper toolset applies from the run's start, before any load, so the approval couldn't cover its tools.

    Not a VCR test: the error is raised at construction, before any model request.
    """
    capability: AbstractCapability[object] = {
        'alone': lambda: _RunCode(id='code', defer_loading='require_approval'),
        'group': lambda: CombinedCapability[object]([_RunCode()], id='code', defer_loading='require_approval'),
        'wrapped': lambda: PrefixTools[object](
            wrapped=_RunCode(), prefix='x', id='code', defer_loading='require_approval'
        ),
    }[shape]()

    with pytest.raises(
        UserError, match=r"`defer_loading='require_approval'` on 'code' can't gate `_RunCode`: it wraps the agent's"
    ):
        Agent(FunctionModel(_model_requests_load), capabilities=[capability])


def test_require_approval_is_rejected_under_a_wrapper_that_is_not_deferred() -> None:
    """A wrapper with its own `id` isn't deferred, so it is registered without the leaf it wraps: still refused.

    Not a VCR test: the error is raised at construction, before any model request.
    """
    wrapper = PrefixTools[object](wrapped=_RunCode(id='code', defer_loading='require_approval'), prefix='x', id='p')

    with pytest.raises(
        UserError, match=r"`defer_loading='require_approval'` on 'code' can't gate `_RunCode`: it wraps the agent's"
    ):
        Agent(FunctionModel(_model_requests_load), capabilities=[wrapper])


@pytest.mark.parametrize('wrapper_defer_loading', [False, True])
def test_require_approval_is_rejected_under_a_wrapper_loaded_without_approval(wrapper_defer_loading: bool) -> None:
    """A wrapper with its own `id` is registered in place of the capability it wraps, so it would skip the approval.

    It doesn't adopt the wrapped capability's `defer_loading`, and its tools and instructions are the wrapped
    capability's, so they'd be offered from the first request, or once the wrapper is loaded, without approval. Not a
    VCR test: the error is raised at construction, before any model request.
    """
    wrapper = PrefixTools[object](
        wrapped=_browser(), prefix='x', id='p', description='Prefixed.', defer_loading=wrapper_defer_loading
    )

    with pytest.raises(
        UserError,
        match=r"`defer_loading='require_approval'` on 'browser' is inside `PrefixTools` 'p', which is loaded in its "
        r'place without the approval',
    ):
        Agent(FunctionModel(_model_requests_load), capabilities=[wrapper])


def test_require_approval_group_is_rejected_under_a_wrapper_loaded_without_approval() -> None:
    """A wrapper with its own `id` over a `'require_approval'` group would offer the group's tools from the start.

    The group is registered too, but the wrapper hands out its tools and instructions. Not a VCR test: the error is
    raised at construction, before any model request.
    """
    group = CombinedCapability[object]([_browser(defer_loading=False)], id='g', defer_loading='require_approval')
    wrapper = PrefixTools[object](wrapped=group, prefix='x', id='p')

    with pytest.raises(UserError, match=r"`defer_loading='require_approval'` on 'g' is inside `PrefixTools` 'p'"):
        Agent(FunctionModel(_model_requests_load), capabilities=[wrapper])


def test_misspelled_require_approval_is_rejected() -> None:
    """A misspelling like `'require-approval'`, with a dash, would leave the capability always on, so it's an error.

    The server is native only, so no local MCP toolset is built, which would need the `mcp` package. Not a VCR test:
    the error is raised while the spec is turned into an agent, before any model request.
    """
    mcp = {
        'url': 'https://mcp.example.com/sse',
        'id': 'search-mcp',
        'description': 'Search MCP server.',
        'native': True,
        'local': False,
        'defer_loading': 'require-approval',
    }
    with pytest.raises(UserError, match="`defer_loading='require-approval'`, which isn't `True`, `False` or"):
        Agent.from_spec({'model': 'test', 'capabilities': [{'MCP': mcp}]})


def test_require_approval_round_trips_through_a_spec() -> None:
    """`'require_approval'` survives `Agent.from_spec`. Not a VCR test: the spec is built before any model request."""
    pytest.importorskip('mcp', reason='mcp package not installed')
    agent = Agent.from_spec(
        {
            'model': 'test',
            'capabilities': [
                {
                    'MCP': {
                        'url': 'https://mcp.example.com/sse',
                        'id': 'search-mcp',
                        'description': 'Search MCP server.',
                        'defer_loading': 'require_approval',
                    }
                }
            ],
        }
    )
    children = agent.root_capability.capabilities
    assert next(c for c in children if isinstance(c, MCP)).defer_loading == 'require_approval'


async def test_load_sharing_its_call_id_with_another_call_loads_nothing() -> None:
    """Two calls with the same id in one response can't make a plain load count as the gated one's.

    History pairs a load's return with its call by id, so a shared id would record the plain capability's load as a
    load of the `'require_approval'` one.
    """
    seen_tools: list[set[str]] = []

    def model(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        seen_tools.append({tool.name for tool in info.function_tools})
        if len(messages) == 1:
            return ModelResponse(
                parts=[
                    ToolCallPart(LOAD_CAPABILITY_TOOL_NAME, {'id': 'reader'}, tool_call_id='dup'),
                    ToolCallPart('final_result', {'nope': 1}, tool_call_id='dup'),
                    ToolCallPart(LOAD_CAPABILITY_TOOL_NAME, {'id': 'browser'}, tool_call_id='dup'),
                ]
            )
        return ModelResponse(parts=[ToolCallPart('final_result', {'response': 1}, tool_call_id='out')])

    reader = Capability[object](id='reader', description='Reads.', defer_loading=True)
    agent = Agent(FunctionModel(model), capabilities=[_browser(), reader], output_type=[int, DeferredToolRequests])
    result = await agent.run('Browse.')

    assert 'open_page' not in seen_tools[-1]
    assert parse_loaded_capabilities(result.all_messages()) == set()


async def test_shared_call_id_still_loads_when_no_capability_needs_approval() -> None:
    """Without a `'require_approval'` capability, a load sharing its call id with another call loads as before."""

    def model(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        if len(messages) == 1:
            return ModelResponse(
                parts=[
                    ToolCallPart(LOAD_CAPABILITY_TOOL_NAME, {'id': 'reader'}, tool_call_id='dup'),
                    ToolCallPart('final_result', {'nope': 1}, tool_call_id='dup'),
                    ToolCallPart(LOAD_CAPABILITY_TOOL_NAME, {'id': 'writer'}, tool_call_id='dup'),
                ]
            )
        return ModelResponse(parts=[ToolCallPart('final_result', {'response': 1}, tool_call_id='out')])

    reader = Capability[object](id='reader', description='Reads.', defer_loading=True)
    writer = Capability[object](id='writer', description='Writes.', defer_loading=True)
    agent = Agent(FunctionModel(model), capabilities=[reader, writer], output_type=[int, DeferredToolRequests])
    result = await agent.run('Read.')

    load_returns = [
        part
        for part in iter_message_parts(result.all_messages(), ModelRequest, ToolReturnPart)
        if part.tool_name == LOAD_CAPABILITY_TOOL_NAME
    ]
    assert [part.content for part in load_returns] == [
        {'message': "Capability 'reader' loaded. Its instructions, if any, follow."},
        {'message': "Capability 'writer' loaded. Its instructions, if any, follow."},
    ]
