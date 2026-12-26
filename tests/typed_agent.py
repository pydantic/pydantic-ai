"""This file is used to test static typing, it's analyzed with pyright and mypy."""
# pyright: reportUnnecessaryTypeIgnoreComment=false

import re
from collections.abc import Awaitable, Callable, Mapping
from dataclasses import dataclass
from decimal import Decimal
from functools import partial
from typing import Annotated, Any, Literal, TypeAlias, TypeVar, assert_type

from pydantic import Field
from starlette.requests import Request

from pydantic_ai import Agent, ModelRetry, RunContext, RunUsage, Tool
from pydantic_ai.agent import AgentRun, AgentRunResult
from pydantic_ai.capabilities import PrepareTools, Thinking, WebSearch
from pydantic_ai.embeddings.settings import EmbeddingSettings
from pydantic_ai.images.settings import ImageGenerationSettings
from pydantic_ai.output import (
    Choice,
    Choices,
    NativeOutput,
    OutputSpec,
    PromptedOutput,
    Rubric,
    StructuredDict,
    TextOutput,
    ToolOutput,
)
from pydantic_ai.settings import ModelSettings
from pydantic_ai.tools import DeferredToolRequests, ToolDefinition
from pydantic_ai.transcription.settings import TranscriptionSettings
from pydantic_ai.ui.vercel_ai import VercelAIAdapter

# Define here so we can check `if MYPY` below. This will not be executed, MYPY will always set it to True
MYPY = False


@dataclass
class MyDeps:
    foo: int
    bar: int


typed_agent = Agent(deps_type=MyDeps, output_type=str)
assert_type(typed_agent, Agent[MyDeps, str])


@typed_agent.system_prompt
async def system_prompt_ok1(ctx: RunContext[MyDeps]) -> str:
    return f'{ctx.deps}'


@typed_agent.system_prompt
def system_prompt_ok2() -> str:
    return 'foobar'


# we have overloads for every possible signature of system_prompt, so the type of decorated functions is correct
assert_type(system_prompt_ok1, Callable[[RunContext[MyDeps]], Awaitable[str | None]])
assert_type(system_prompt_ok2, Callable[[], str | None])


@typed_agent.tool
async def ok_tool(ctx: RunContext[MyDeps], x: str) -> str:
    assert_type(ctx.deps, MyDeps)
    total = ctx.deps.foo + ctx.deps.bar
    return f'{x} {total}'


# we can't add overloads for every possible signature of tool, so the type of ok_tool is obscured
assert_type(ok_tool, Callable[[RunContext[MyDeps], str], str])  # type: ignore[assert-type]


async def prep_ok(ctx: RunContext[MyDeps], tool_def: ToolDefinition) -> ToolDefinition | None:
    if ctx.deps.foo == 42:
        return None
    else:
        return tool_def


@typed_agent.tool(prepare=prep_ok)
def ok_tool_prepare(ctx: RunContext[MyDeps], x: int, y: str) -> str:
    return f'{ctx.deps.foo} {x} {y}'


async def prep_wrong_type(ctx: RunContext[int], tool_def: ToolDefinition) -> ToolDefinition | None:
    if ctx.deps == 42:
        return None
    else:
        return tool_def


@typed_agent.tool(prepare=prep_wrong_type)  # type: ignore[arg-type]
def wrong_tool_prepare(ctx: RunContext[MyDeps], x: int, y: str) -> str:
    return f'{ctx.deps.foo} {x} {y}'


# args_validator: matching params
def args_validator_ok(ctx: RunContext[MyDeps], x: int, y: str) -> None:
    pass


@typed_agent.tool(args_validator=args_validator_ok)
def ok_tool_args_validator(ctx: RunContext[MyDeps], x: int, y: str) -> str:
    return f'{ctx.deps.foo} {x} {y}'


# args_validator: wrong params
def args_validator_wrong_params(ctx: RunContext[MyDeps], a: float) -> None:
    pass


@typed_agent.tool(args_validator=args_validator_wrong_params)  # type: ignore[arg-type]
def wrong_tool_args_validator(ctx: RunContext[MyDeps], x: int, y: str) -> str:
    return f'{ctx.deps.foo} {x} {y}'


# args_validator: wrong deps type
def args_validator_wrong_deps(ctx: RunContext[int], x: int, y: str) -> None:
    pass


@typed_agent.tool(args_validator=args_validator_wrong_deps)  # type: ignore[arg-type]
def wrong_deps_tool_args_validator(ctx: RunContext[MyDeps], x: int, y: str) -> str:
    return f'{ctx.deps.foo} {x} {y}'


# args_validator on tool_plain: matching params
def plain_args_validator_ok(ctx: RunContext[MyDeps], x: str) -> None:
    pass


@typed_agent.tool_plain(args_validator=plain_args_validator_ok)
def ok_tool_plain_args_validator(x: str) -> str:
    return x


# args_validator on tool_plain: wrong params
def plain_args_validator_wrong(ctx: RunContext[MyDeps], a: float) -> None:
    pass


@typed_agent.tool_plain(args_validator=plain_args_validator_wrong)  # type: ignore[arg-type]
def wrong_tool_plain_args_validator(x: str) -> str:
    return x


# args_validator on tool_plain: wrong deps
def plain_args_validator_wrong_deps(ctx: RunContext[int], x: str) -> None:
    pass


@typed_agent.tool_plain(args_validator=plain_args_validator_wrong_deps)  # type: ignore[arg-type]
def wrong_deps_tool_plain_args_validator(x: str) -> str:
    return x


@typed_agent.tool_plain
def ok_tool_plain(x: str) -> dict[str, str]:
    return {'x': x}


@typed_agent.tool_plain
async def ok_json_list(x: str) -> list[str | int]:
    return [x, 1]


@typed_agent.tool
async def ok_ctx(ctx: RunContext[MyDeps], x: str) -> list[int | str]:
    return [ctx.deps.foo, ctx.deps.bar, x]


@typed_agent.tool
async def bad_tool1(ctx: RunContext[MyDeps], x: str) -> str:
    total = ctx.deps.foo + ctx.deps.spam  # type: ignore[attr-defined]
    return f'{x} {total}'


@typed_agent.tool  # type: ignore[arg-type]
async def bad_tool2(ctx: RunContext[int], x: str) -> str:
    return f'{x} {ctx.deps}'


@typed_agent.output_validator
def ok_validator_simple(data: str) -> str:
    return data


@typed_agent.output_validator
async def ok_validator_ctx(ctx: RunContext[MyDeps], data: str) -> str:
    if ctx.deps.foo == 1:
        raise ModelRetry('foo is 1')
    return data


# we have overloads for every possible signature of output_validator, so the type of decorated functions is correct
assert_type(ok_validator_simple, Callable[[str], str])
assert_type(ok_validator_ctx, Callable[[RunContext[MyDeps], str], Awaitable[str]])


@typed_agent.output_validator  # type: ignore[arg-type]
async def output_validator_wrong(ctx: RunContext[int], result: str) -> str:
    return result


def run_sync() -> None:
    result = typed_agent.run_sync('testing', deps=MyDeps(foo=1, bar=2))
    assert_type(result, AgentRunResult[str])
    assert_type(result.output, str)
    # `result.usage` must resolve to a concrete type, not `Any` (issue #5525)
    _usage: RunUsage = result.usage
    assert_type(result.usage, RunUsage)


async def run_stream() -> None:
    async with typed_agent.run_stream('testing', deps=MyDeps(foo=1, bar=2)) as streamed_result:
        result_items = [chunk async for chunk in streamed_result.stream_output()]
        assert_type(result_items, list[str])


def run_with_override() -> None:
    with typed_agent.override(deps=MyDeps(1, 2)):
        typed_agent.run_sync('testing', deps=MyDeps(3, 4))

    # invalid deps
    with typed_agent.override(deps=123):  # type: ignore[arg-type]
        typed_agent.run_sync('testing', deps=MyDeps(3, 4))


T = TypeVar('T')


# A generic `OutputSpec[T]` passed on to a run keeps its type variable (issue #8717)
async def run_with_output_spec(output_type: OutputSpec[T]) -> T:
    result = await typed_agent.run('testing', deps=MyDeps(1, 2), output_type=output_type)
    assert_type(result, AgentRunResult[T])
    return result.output


def run_sync_with_output_spec(output_type: OutputSpec[T]) -> T:
    result = typed_agent.run_sync('testing', deps=MyDeps(1, 2), output_type=output_type)
    assert_type(result, AgentRunResult[T])
    return result.output


async def run_stream_with_output_spec(output_type: OutputSpec[T]) -> T:
    async with typed_agent.run_stream('testing', deps=MyDeps(1, 2), output_type=output_type) as streamed_result:
        return await streamed_result.get_output()


async def iter_with_output_spec(output_type: OutputSpec[T]) -> None:
    async with typed_agent.iter('testing', deps=MyDeps(1, 2), output_type=output_type) as agent_run:
        assert_type(agent_run, AgentRun[MyDeps, T])


@dataclass
class Foo:
    a: int


@dataclass
class Bar:
    b: str


union_agent: Agent[object, Foo | Bar] = Agent(output_type=Foo | Bar)  # type: ignore[arg-type]
assert_type(union_agent, Agent[object, Foo | Bar])


def run_sync3() -> None:
    result = union_agent.run_sync('testing')
    assert_type(result, AgentRunResult[Foo | Bar])
    assert_type(result.output, Foo | Bar)


MyUnion: TypeAlias = 'Foo | Bar'
union_agent2: Agent[object, MyUnion] = Agent(output_type=MyUnion)  # type: ignore[call-overload]
assert_type(union_agent2, Agent[object, MyUnion])

# `None` is only an output type alongside another one: on its own, it raises a `UserError`.
# mypy refuses it, but pyright accepts it as a `TypeForm`, the same way it accepts `[Foo, None]`.
Agent(output_type=None)  # type: ignore[call-overload]

structured_dict = StructuredDict(
    {
        'type': 'object',
        'properties': {'name': {'type': 'string'}, 'age': {'type': 'integer'}},
        'required': ['name', 'age'],
    }
)
structured_dict_agent = Agent(output_type=structured_dict)
assert_type(structured_dict_agent, Agent[object, dict[str, Any]])

# `from_spec` and `from_file` infer the output type from `output_type`, the same way `Agent()` does.
assert_type(Agent.from_spec({}), Agent[object, str])
assert_type(Agent.from_spec({}, output_type=Foo), Agent[object, Foo])
assert_type(Agent.from_spec({}, deps_type=MyDeps), Agent[MyDeps, str])
assert_type(Agent.from_spec({}, deps_type=MyDeps, output_type=Foo), Agent[MyDeps, Foo])
assert_type(Agent.from_file('agent.yaml'), Agent[object, str])
assert_type(Agent.from_file('agent.yaml', output_type=Foo), Agent[object, Foo])
assert_type(Agent.from_file('agent.yaml', deps_type=MyDeps), Agent[MyDeps, str])
assert_type(Agent.from_file('agent.yaml', deps_type=MyDeps, output_type=Foo), Agent[MyDeps, Foo])


@dataclass
class Doc:
    id: str
    title: str


docs = [Doc(id='rfc-6265', title='Cookies')]


def click(target: str) -> str:
    return f'clicked {target}'


async def look() -> int:
    return 1


assert_type(Agent(output_type=Choices({'refund': 'Money back.', 'replace': 'A new one.'})).run_sync('x').output, str)
assert_type(Agent(output_type=Choices(['yes', 'no'])).run_sync('x').output, str)
assert_type(Agent(output_type=Choices({0: 'It can wait.', 1: 'Handle it today.'})).run_sync('x').output, int)
assert_type(Agent(output_type=Choices([200, 404])).run_sync('x').output, int)
assert_type(Agent(output_type=Rubric(['It can wait.', 'Handle it today.'])).run_sync('x').output, int)
assert_type(Agent(output_type=Rubric({1: 'Poor.', 2: 'Good.'})).run_sync('x').output, int)
assert_type(
    Agent(output_type=Choices({doc.id: Choice(doc.title, value=doc) for doc in docs})).run_sync('x').output, Doc
)
assert_type(Agent(output_type=Choices({0: Choice('The first.', value=docs[0])})).run_sync('x').output, Doc)
# The same widening for whole-number keys, with the same mypy inference gap as the string-keyed case below.
assert_type(  # type: ignore[assert-type]
    Agent(
        output_type=Choices({0: 'Say nothing.', 1: Choice('Cite it.', value=docs[0])})  # type: ignore[dict-item]
    )
    .run_sync('x')
    .output,
    int | Doc,
)
# A callable value is called, so the output is what the action returns, not the action itself.
assert_type(
    Agent(output_type=Choices({'login': Choice('The Login button.', value=partial(click, 'login'))}))
    .run_sync('x')
    .output,
    str,
)
assert_type(Agent(output_type=Choices({'look': Choice('Look again.', value=look)})).run_sync('x').output, int)
assert_type(
    Agent(output_type=Choices({'abstain': Choice('Do nothing.', value=lambda: Decimal(0))})).run_sync('x').output,
    Decimal,
)
# Mixing plain descriptions with `Choice` values widens the output to the union. Mypy infers the dict
# literal as `dict[str, str]` from the first overload's context and reports the union as `str`.
assert_type(  # type: ignore[assert-type]
    Agent(
        output_type=Choices({'cite': Choice('Cite it.', value=docs[0]), 'skip': 'Say nothing.'})  # type: ignore[dict-item]
    )
    .run_sync('x')
    .output,
    str | Doc,
)


def foobar_ctx(ctx: RunContext[int], x: str, y: int) -> Decimal:
    return Decimal(x) + y


async def foobar_plain(x: int, y: int) -> int:
    return x * y


def str_to_regex(text: str) -> re.Pattern[str]:
    return re.compile(text)


def str_to_regex_with_ctx(ctx: RunContext[int], text: str) -> re.Pattern[str]:
    return re.compile(text)


class MyClass:
    def my_method(self) -> bool:
        return True


decimal_function_agent = Agent(output_type=foobar_ctx)
assert_type(decimal_function_agent, Agent[object, Decimal])

bool_method_agent = Agent(output_type=MyClass().my_method)
assert_type(bool_method_agent, Agent[object, bool])

if MYPY:
    # mypy requires the generic parameters to be specified explicitly to be happy here
    async_int_function_agent = Agent[object, int](output_type=foobar_plain)
    assert_type(async_int_function_agent, Agent[object, int])

    two_models_output_agent = Agent[object, Foo | Bar](output_type=[Foo, Bar])
    assert_type(two_models_output_agent, Agent[object, Foo | Bar])

    two_scalars_output_agent = Agent[object, int | str](output_type=[int, str])
    assert_type(two_scalars_output_agent, Agent[object, int | str])

    none_output_agent = Agent[object, Foo | Bar | None](output_type=[Foo, Bar, None])
    assert_type(none_output_agent, Agent[object, Foo | Bar | None])

    # Whether mypy accepts the union as a `TypeForm` depends on the Python version it checks against
    marker: ToolOutput[bool | tuple[str, int]] = ToolOutput(bool | tuple[str, int])  # type: ignore[arg-type,unused-ignore]
    complex_output_agent = Agent[object, Foo | Bar | Decimal | int | bool | tuple[str, int] | str | re.Pattern[str]](
        output_type=[str, Foo, Bar, foobar_ctx, ToolOutput[int](foobar_plain), marker, TextOutput(str_to_regex)]
    )
    assert_type(
        complex_output_agent, Agent[object, Foo | Bar | Decimal | int | bool | tuple[str, int] | str | re.Pattern[str]]
    )

    complex_deferred_output_agent = Agent[
        object, Foo | Bar | Decimal | int | bool | tuple[str, int] | str | re.Pattern[str] | DeferredToolRequests
    ](output_type=[complex_output_agent.output_type, DeferredToolRequests])
    assert_type(
        complex_deferred_output_agent,
        Agent[
            object, Foo | Bar | Decimal | int | bool | tuple[str, int] | str | re.Pattern[str] | DeferredToolRequests
        ],
    )
else:
    # pyright is able to correctly infer the type here
    async_int_function_agent = Agent(output_type=foobar_plain)
    assert_type(async_int_function_agent, Agent[object, int])

    two_models_output_agent = Agent(output_type=[Foo, Bar])
    assert_type(two_models_output_agent, Agent[object, Foo | Bar])

    two_scalars_output_agent = Agent(output_type=[int, str])
    assert_type(two_scalars_output_agent, Agent[object, int | str])

    # `None` in a sequence of output types adds `None` to the output type, however the sequence is built
    none_output_agent = Agent(output_type=[Foo, Bar, None])
    assert_type(none_output_agent, Agent[object, Foo | Bar | None])
    assert_type(none_output_agent.run_sync('x').output, Foo | Bar | None)
    assert_type(Agent(output_type=[Foo, None]), Agent[object, Foo | None])
    assert_type(Agent(output_type=[str, Foo, None]), Agent[object, str | Foo | None])
    assert_type(Agent(output_type=[ToolOutput(Foo), None]), Agent[object, Foo | None])
    assert_type(ToolOutput(None, name='nothing'), ToolOutput[None])
    assert_type(Agent(output_type=[Foo, ToolOutput(None, name='nothing')]), Agent[object, Foo | None])
    assert_type(
        Agent(output_type=[ToolOutput(Foo), ToolOutput(type_=None, name='nothing', description='Nothing to do.')]),
        Agent[object, Foo | None],
    )
    assert_type(Agent(output_type=NativeOutput([Foo, None])), Agent[object, Foo | None])
    assert_type(Agent(output_type=PromptedOutput([Foo, None])), Agent[object, Foo | None])
    assert_type(Agent(output_type=[[Foo, None], Bar]), Agent[object, Foo | None | Bar])
    assert_type(Agent(output_type=Foo | None), Agent[object, Foo | None])
    assert_type(typed_agent.run_sync('x', deps=MyDeps(foo=1, bar=2), output_type=[Foo, None]).output, Foo | None)

    # A type form such as `Annotated[...]`, `Literal[...]` or a class union binds the type it spells
    Confidence = Annotated[float, Field(ge=0, le=1)]
    assert_type(Agent(output_type=Confidence), Agent[object, float])
    assert_type(Agent(output_type=Annotated[float, Field(ge=0, le=1)]), Agent[object, float])
    assert_type(Agent(output_type=Annotated[Foo, 'meta']), Agent[object, Foo])
    assert_type(Agent(output_type=[Annotated[Foo, 'meta'], Bar]), Agent[object, Foo | Bar])
    assert_type(Agent(output_type=[Confidence, None]), Agent[object, float | None])
    assert_type(
        Agent(output_type=[Foo, Annotated[None, Field(description='Nothing to do.')]]), Agent[object, Foo | None]
    )
    assert_type(Agent(output_type=ToolOutput(Confidence)), Agent[object, float])
    assert_type(Agent(output_type=NativeOutput([Confidence, Foo])), Agent[object, float | Foo])
    assert_type(Agent(output_type=PromptedOutput(Confidence)), Agent[object, float])
    assert_type(typed_agent.run_sync('x', deps=MyDeps(foo=1, bar=2), output_type=Confidence).output, float)
    assert_type(Agent(output_type=Literal['a', 'b']), Agent[object, Literal['a', 'b']])
    assert_type(Agent(output_type=Foo | Bar), Agent[object, Foo | Bar])
    assert_type(Agent(output_type=Annotated[Foo, 'meta'] | Bar), Agent[object, Foo | Bar])
    assert_type(Agent(output_type=Confidence | None), Agent[object, float | None])
    assert_type(ToolOutput(bool | tuple[str, int]), ToolOutput[bool | tuple[str, int]])

    marker: ToolOutput[bool | tuple[str, int]] = ToolOutput(bool | tuple[str, int])  # type: ignore[arg-type]
    complex_output_agent = Agent(
        output_type=[str, Foo, Bar, foobar_ctx, ToolOutput(foobar_plain), marker, TextOutput(str_to_regex)]
    )
    assert_type(
        complex_output_agent, Agent[object, Foo | Bar | Decimal | int | bool | tuple[str, int] | str | re.Pattern[str]]
    )

    complex_deferred_output_agent = Agent(output_type=[complex_output_agent.output_type, DeferredToolRequests])
    assert_type(
        complex_deferred_output_agent,
        Agent[
            object, Foo | Bar | Decimal | int | bool | tuple[str, int] | str | re.Pattern[str] | DeferredToolRequests
        ],
    )


Tool(foobar_ctx, takes_ctx=True)
Tool(foobar_ctx)
Tool(foobar_plain, takes_ctx=False)
assert_type(Tool(foobar_plain), Tool)
assert_type(Tool(foobar_plain), Tool)


# Tool constructor with args_validator: matching params
def tool_init_validator_ok(ctx: RunContext[int], x: str, y: int) -> None:
    pass


Tool(foobar_ctx, args_validator=tool_init_validator_ok)


# Tool constructor with args_validator: wrong params
def tool_init_validator_wrong(ctx: RunContext[int], a: float) -> None:
    pass


Tool(foobar_ctx, args_validator=tool_init_validator_wrong)  # type: ignore[arg-type]


# Tool constructor with args_validator: wrong deps
def tool_init_validator_wrong_deps(ctx: RunContext[str], x: str, y: int) -> None:
    pass


Tool(foobar_ctx, args_validator=tool_init_validator_wrong_deps)  # type: ignore[arg-type]

# unfortunately we can't type check these cases, since from a typing perspect `foobar_ctx` is valid as a plain tool
Tool(foobar_ctx, takes_ctx=False)
Tool(foobar_plain, takes_ctx=True)

Agent('test', tools=[foobar_ctx], deps_type=int)
Agent('test', tools=[foobar_plain], deps_type=int)
Agent('test', tools=[foobar_plain])
Agent('test', tools=[Tool(foobar_ctx)], deps_type=int)
Agent('test', tools=[Tool(foobar_ctx), foobar_ctx, foobar_plain], deps_type=int)
Agent('test', tools=[Tool(foobar_ctx), foobar_ctx, Tool(foobar_plain)], deps_type=int)

Agent('test', tools=[foobar_ctx], deps_type=str)  # pyright: ignore[reportArgumentType,reportCallIssue]
Agent('test', tools=[Tool(foobar_ctx), Tool(foobar_plain)], deps_type=str)  # pyright: ignore[reportArgumentType,reportCallIssue]
Agent('test', tools=[foobar_ctx])  # pyright: ignore[reportArgumentType,reportCallIssue]
Agent('test', tools=[Tool(foobar_ctx)])  # pyright: ignore[reportArgumentType,reportCallIssue]
# since deps are not set, they default to `None`, so can't be `int`
Agent('test', tools=[Tool(foobar_plain)], deps_type=int)  # pyright: ignore[reportArgumentType,reportCallIssue]

# TextOutput with RunContext uses RunContext[Any], so deps_type is not checked.
# This is intentional: type checking deps in output functions isn't feasible because
# ToolOutput and plain output functions take arbitrary args, so the type checker
# treats RunContext as just another arg rather than enforcing deps_type compatibility.
text_output_with_ctx = TextOutput(str_to_regex_with_ctx)
assert_type(text_output_with_ctx, TextOutput[re.Pattern[str]])
Agent('test', output_type=text_output_with_ctx, deps_type=int)
Agent('test', output_type=text_output_with_ctx, deps_type=str)
Agent('test', output_type=text_output_with_ctx)

# prepare example from docs:


def greet(name: str) -> str:
    return f'hello {name}'


async def prepare_greet(ctx: RunContext[str], tool_def: ToolDefinition) -> ToolDefinition | None:
    d = f'Name of the {ctx.deps} to greet.'
    tool_def.parameters_json_schema['properties']['name']['description'] = d
    return tool_def


greet_tool = Tool(greet, prepare=prepare_greet)
assert_type(greet_tool, Tool[str])
greet_agent = Agent[str, str]('test', tools=[greet_tool], deps_type=str)

result = greet_agent.run_sync('testing...', deps='human')
assert result.output == '{"greet":"hello a"}'

if not MYPY:
    default_agent = Agent()
    assert_type(default_agent, Agent[object, str])
    assert_type(default_agent, Agent[object])
    assert_type(default_agent, Agent)

partial_agent: Agent[MyDeps] = Agent(deps_type=MyDeps)
assert_type(partial_agent, Agent[MyDeps, str])
assert_type(partial_agent, Agent[MyDeps])

req = Request({})
coro = VercelAIAdapter.dispatch_request(req, agent=Agent('test'))
coro = VercelAIAdapter.dispatch_request(req, agent=Agent('test', deps_type=MyDeps), deps=MyDeps(foo=1, bar=2))
coro = VercelAIAdapter.dispatch_request(req, agent=Agent('test', output_type=Foo))
coro = VercelAIAdapter.dispatch_request(req, agent=Agent('test'), output_type=Foo)
coro = VercelAIAdapter.dispatch_request(
    req, agent=Agent('test', deps_type=MyDeps, output_type=Foo), deps=MyDeps(foo=1, bar=2)
)

# --- Capability type inference ---

# Thinking is AbstractCapability[Any], so it works with any deps type without annotation
Agent('test', deps_type=MyDeps, capabilities=[Thinking()])
Agent('test', capabilities=[Thinking(effort='high')])

if not MYPY:
    # pyright can infer AgentDepsT from capabilities; mypy cannot
    # WebSearch is NativeOrLocalTool[AgentDepsT]; with defaults, AgentDepsT is unconstrained
    Agent('test', deps_type=MyDeps, capabilities=[WebSearch(local='duckduckgo')])
    Agent('test', capabilities=[WebSearch(local='duckduckgo')])

    # WebSearch with a deps-typed local Tool constrains AgentDepsT
    def my_search(ctx: RunContext[MyDeps], query: str) -> str:
        return f'{ctx.deps} {query}'

    my_search_tool = Tool(my_search)
    assert_type(my_search_tool, Tool[MyDeps])
    Agent('test', deps_type=MyDeps, capabilities=[WebSearch(local=my_search_tool)])
    Agent('test', deps_type=MyDeps, capabilities=[WebSearch(local=my_search)])

    # PrepareTools with a deps-typed ToolsPrepareFunc constrains AgentDepsT

    async def my_prepare(ctx: RunContext[MyDeps], tool_defs: list[ToolDefinition]) -> list[ToolDefinition]:
        return tool_defs

    Agent('test', deps_type=MyDeps, capabilities=[PrepareTools(my_prepare)])

    # Wrong deps type on PrepareTools should be a type error

    async def wrong_prepare(ctx: RunContext[int], tool_defs: list[ToolDefinition]) -> list[ToolDefinition]:
        return tool_defs

    Agent('test', deps_type=MyDeps, capabilities=[PrepareTools(wrong_prepare)])  # pyright: ignore[reportArgumentType,reportCallIssue]

    # PrepareTools callbacks must return a list; return None from the callback is a type error

    async def none_prepare(ctx: RunContext[MyDeps], tool_defs: list[ToolDefinition]) -> list[ToolDefinition] | None:
        return None

    Agent('test', deps_type=MyDeps, capabilities=[PrepareTools(none_prepare)])  # pyright: ignore[reportArgumentType,reportCallIssue]

# --- `extra_body` settings typing (#12185) ---

extra_body_mapping: Mapping[str, object] = {'key': 1}

ModelSettings(extra_body={'key': 1})
ModelSettings(extra_body=None)
ModelSettings(extra_body=extra_body_mapping)
EmbeddingSettings(extra_body={'key': 1})
EmbeddingSettings(extra_body=None)
EmbeddingSettings(extra_body=extra_body_mapping)
ImageGenerationSettings(extra_body={'key': 1})
ImageGenerationSettings(extra_body=None)
ImageGenerationSettings(extra_body=extra_body_mapping)
TranscriptionSettings(extra_body={'key': 1})
TranscriptionSettings(extra_body=None)
TranscriptionSettings(extra_body=extra_body_mapping)

# Non-mapping `extra_body` values are type errors on every settings class
ModelSettings(extra_body=['not-a-mapping'])  # type: ignore[typeddict-item]
EmbeddingSettings(extra_body='not-a-mapping')  # type: ignore[typeddict-item]
ImageGenerationSettings(extra_body=123)  # type: ignore[typeddict-item]
TranscriptionSettings(extra_body=['not-a-mapping'])  # type: ignore[typeddict-item]
