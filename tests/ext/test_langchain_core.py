"""`tool_from_langchain` against real `langchain_core` tools.

`langchain_core` is installed by the `voyageai` extra, on Python versions below 3.14.
"""

from __future__ import annotations

import functools
import threading
from unittest.mock import patch

import pytest
from pydantic import BaseModel, field_validator, model_validator

from pydantic_ai import Agent, RunContext, ToolDefinition
from pydantic_ai.capabilities import Hooks
from pydantic_ai.ext.langchain import LangChainToolset, tool_from_langchain
from pydantic_ai.messages import ToolCallPart

from .._inline_snapshot import snapshot
from ..conftest import try_import

with try_import() as imports_successful:
    from langchain_core.callbacks import BaseCallbackHandler, CallbackManagerForToolRun
    from langchain_core.runnables import RunnableConfig
    from langchain_core.tools import (
        BaseTool,
        StructuredTool,
        ToolException,
        tool,  # pyright: ignore[reportUnknownVariableType]
    )
    from pydantic.v1 import BaseModel as BaseModelV1, validator  # pyright: ignore[reportUnknownVariableType]

    class CityArgs(BaseModel):
        city: str

    async def from_coroutine(city: str) -> str:
        return 'from coroutine'

    def from_func(city: str) -> str:
        return 'from func'

    class CityAndUnitsArgs(BaseModel):
        city: str
        units: str = 'celsius'

    class RecordsToolInput(StructuredTool):
        """Overrides only `arun`, so its sync path stays LangChain's, and returns the input it receives."""

        async def arun(self, *args: object, **kwargs: object) -> str:
            return repr(args[0])

    class OverridesPrivateRun(StructuredTool):
        def _run(self, *args: object, **kwargs: object) -> str:
            return 'from _run override'

    class OverridesPublicRun(StructuredTool):
        def run(self, *args: object, **kwargs: object) -> str:
            return 'from run override'

    class WrapsPublicRun(StructuredTool):
        @functools.wraps(StructuredTool.run)
        def run(  # pyright: ignore[reportIncompatibleMethodOverride]
            self, *args: object, **kwargs: object
        ) -> str:
            return 'from wrapped run override'

    class RejectedArgs(BaseModel):
        city: str

        @field_validator('city')
        @classmethod
        def reject(cls, value: str) -> str:
            raise ValueError('rejected')

    class RejectedArgsV1(BaseModelV1):
        city: str

        @validator('city')  # pyright: ignore[reportUntypedFunctionDecorator]
        def reject(cls, value: str) -> str:
            raise ValueError('rejected')

    class MutatingArgs(BaseModel):
        city: str

        @model_validator(mode='before')
        @classmethod
        def mark(cls, data: dict[str, str]) -> dict[str, str]:
            data['city'] += '!'
            return data

    class RecordsCallbacks(BaseCallbackHandler):
        def __init__(self) -> None:
            self.events: list[str] = []

        def on_tool_start(self, *args: object, **kwargs: object) -> None:
            self.events.append('start')

        def on_tool_end(self, *args: object, **kwargs: object) -> None:
            self.events.append('end')

        def on_tool_error(self, error: BaseException, **kwargs: object) -> None:
            self.events.append(type(error).__name__)

    async def echo(city: str) -> str:
        return city

    def raise_tool_error(city: str) -> str:
        raise ToolException('from func')

    async def raise_tool_error_async(city: str) -> str:
        raise ToolException('from coroutine')

    @tool
    async def async_decorated(city: str) -> str:
        """Look up a city."""
        return 'from coroutine'


pytestmark = pytest.mark.skipif(not imports_successful(), reason='langchain-core not installed')


def run_output(langchain_tool: BaseTool) -> str:
    agent = Agent('test', tools=[tool_from_langchain(langchain_tool)])
    return agent.run_sync('foobar').output


def test_async_decorated_tool():
    """`@tool` on an `async def` is awaited.

    Not a VCR test: the behavior is local tool dispatch, and `TestModel` reaches it without a provider.
    """
    assert run_output(async_decorated) == snapshot('{"async_decorated":"from coroutine"}')


def test_async_tool_in_toolset():
    """`LangChainToolset` awaits a coroutine-only tool.

    Not a VCR test: the behavior is local tool dispatch, and `TestModel` reaches it without a provider.
    """
    agent = Agent('test', toolsets=[LangChainToolset([async_decorated])])
    assert agent.run_sync('foobar').output == snapshot('{"async_decorated":"from coroutine"}')


def test_async_tool_receives_schema_defaults():
    """An argument the model leaves out reaches `arun()` with its schema default.

    Not a VCR test: the behavior is local argument handling, and `TestModel` reaches it without a provider.
    """
    langchain_tool = RecordsToolInput(
        name='lookup', description='Look up a city.', args_schema=CityAndUnitsArgs, coroutine=from_coroutine
    )
    assert run_output(langchain_tool) == snapshot("{\"lookup\":\"{'units': 'celsius', 'city': 'a'}\"}")


def test_private_run_override_is_kept():
    """A subclass that overrides `_run` keeps its sync path.

    Not a VCR test: the behavior is local tool dispatch, and `TestModel` reaches it without a provider.
    """
    langchain_tool = OverridesPrivateRun(
        name='lookup', description='Look up a city.', args_schema=CityArgs, coroutine=from_coroutine
    )
    assert run_output(langchain_tool) == snapshot('{"lookup":"from _run override"}')


def test_public_run_override_is_kept():
    """A subclass that overrides `run` keeps its sync path.

    Not a VCR test: the behavior is local tool dispatch, and `TestModel` reaches it without a provider.
    """
    langchain_tool = OverridesPublicRun(
        name='lookup', description='Look up a city.', args_schema=CityArgs, coroutine=from_coroutine
    )
    assert run_output(langchain_tool) == snapshot('{"lookup":"from run override"}')


def test_wrapped_run_override_is_kept():
    """A `run` override that `functools.wraps` LangChain's keeps its sync path.

    Not a VCR test: the behavior is local tool dispatch, and `TestModel` reaches it without a provider.
    """
    langchain_tool = WrapsPublicRun(
        name='lookup', description='Look up a city.', args_schema=CityArgs, coroutine=from_coroutine
    )
    assert run_output(langchain_tool) == snapshot('{"lookup":"from wrapped run override"}')


def test_tool_with_func_and_coroutine():
    """A tool with both `func` and `coroutine` is called synchronously.

    Not a VCR test: the behavior is local tool dispatch, and `TestModel` reaches it without a provider.
    """
    langchain_tool = StructuredTool.from_function(  # pyright: ignore[reportUnknownMemberType]
        func=from_func, coroutine=from_coroutine, name='lookup', description='Look up a city.'
    )
    assert run_output(langchain_tool) == snapshot('{"lookup":"from func"}')


def test_func_assigned_after_wrapping():
    """A `func` assigned after wrapping is called.

    Not a VCR test: the behavior is local tool dispatch, and `TestModel` reaches it without a provider.
    """
    langchain_tool = StructuredTool(
        name='lookup', description='Look up a city.', args_schema=CityArgs, coroutine=from_coroutine
    )
    agent = Agent('test', tools=[tool_from_langchain(langchain_tool)])
    langchain_tool.func = from_func
    assert agent.run_sync('foobar').output == '{"lookup":"from func"}'


def test_run_replaced_on_the_instance():
    """A `run` set on one instance is called.

    Not a VCR test: the behavior is local tool dispatch, and `TestModel` reaches it without a provider.
    """
    langchain_tool = StructuredTool(
        name='lookup', description='Look up a city.', args_schema=CityArgs, coroutine=from_coroutine
    )

    def replacement(*args: object, **kwargs: object) -> str:
        return 'from replacement'

    object.__setattr__(langchain_tool, 'run', replacement)
    assert run_output(langchain_tool) == '{"lookup":"from replacement"}'


@pytest.mark.parametrize('sync', [True, False])
def test_handled_tool_error(sync: bool):
    """`handle_tool_error` returns its message for an error from `func` or from the coroutine.

    Not a VCR test: the behavior is local tool dispatch, and `TestModel` reaches it without a provider.
    """
    langchain_tool = StructuredTool(
        name='lookup',
        description='Look up a city.',
        args_schema=CityArgs,
        func=raise_tool_error if sync else None,
        coroutine=raise_tool_error_async,
        handle_tool_error=True,
    )
    source = 'func' if sync else 'coroutine'
    assert run_output(langchain_tool) == f'{{"lookup":"from {source}"}}'


@pytest.mark.parametrize('sync', [True, False])
def test_handled_validation_error(sync: bool):
    """`handle_validation_error` returns its message from `run()`.

    Not a VCR test: the behavior is local tool dispatch, and `TestModel` reaches it without a provider.
    """
    langchain_tool = StructuredTool(
        name='lookup',
        description='Look up a city.',
        args_schema=RejectedArgs,
        func=from_func if sync else None,
        coroutine=from_coroutine,
        handle_validation_error='invalid input',
    )
    assert run_output(langchain_tool) == snapshot('{"lookup":"invalid input"}')


@pytest.mark.parametrize('sync', [True, False])
def test_handled_validation_error_with_v1_schema(sync: bool):
    """A Pydantic v1 `args_schema`, which `arun()` does not handle, keeps the message from `run()`.

    Not a VCR test: the behavior is local tool dispatch, and `TestModel` reaches it without a provider.
    """
    langchain_tool = StructuredTool(
        name='lookup',
        description='Look up a city.',
        args_schema=CityArgs,
        func=from_func if sync else None,
        coroutine=from_coroutine,
        handle_validation_error='invalid input',
    )
    agent = Agent('test', tools=[tool_from_langchain(langchain_tool)])
    # Wrapping reads the JSON schema through Pydantic v2 methods, so the v1 model is set afterwards.
    langchain_tool.args_schema = RejectedArgsV1  # pyright: ignore[reportAttributeAccessIssue]
    assert agent.run_sync('foobar').output == '{"lookup":"invalid input"}'


def test_run_patched_on_the_class():
    """A `run` patched on LangChain's class is called.

    Not a VCR test: the behavior is local tool dispatch, and `TestModel` reaches it without a provider.
    """
    langchain_tool = StructuredTool(
        name='lookup', description='Look up a city.', args_schema=CityArgs, coroutine=from_coroutine
    )
    with patch.object(StructuredTool, 'run', return_value='from mock'):
        assert run_output(langchain_tool) == '{"lookup":"from mock"}'


def test_async_tool_callbacks():
    """Callbacks see the failed `run()` before the `arun()` call.

    Not a VCR test: the behavior is local tool dispatch, and `TestModel` reaches it without a provider.
    """
    callbacks = RecordsCallbacks()
    langchain_tool = StructuredTool(
        name='lookup',
        description='Look up a city.',
        args_schema=CityArgs,
        coroutine=from_coroutine,
        callbacks=[callbacks],
    )
    run_output(langchain_tool)
    assert callbacks.events == snapshot(['start', 'NotImplementedError', 'start', 'end'])


def test_async_tool_validator_that_modifies_its_input():
    """A validator that modifies the dict it receives is applied once to what the coroutine gets.

    Not a VCR test: the behavior is local tool dispatch, and `TestModel` reaches it without a provider.
    """
    langchain_tool = StructuredTool(
        name='lookup', description='Look up a city.', args_schema=MutatingArgs, coroutine=echo
    )
    assert run_output(langchain_tool) == snapshot('{"lookup":"a!"}')


def test_run_patched_on_the_class_to_raise():
    """A `_run` patched on LangChain's class keeps the error it raises.

    Not a VCR test: the behavior is local tool dispatch, and `TestModel` reaches it without a provider.
    """

    def disabled(*args: object, **kwargs: object) -> str:
        raise NotImplementedError('disabled')

    langchain_tool = StructuredTool(
        name='lookup', description='Look up a city.', args_schema=CityArgs, coroutine=from_coroutine
    )
    with patch.object(StructuredTool, '_run', disabled), pytest.raises(NotImplementedError, match='disabled'):
        run_output(langchain_tool)


def test_validator_that_raises_not_implemented_error():
    """A validator's `NotImplementedError` is re-raised after one validation.

    Not a VCR test: the behavior is local tool dispatch, and `TestModel` reaches it without a provider.
    """
    calls: list[str] = []

    class Unimplemented(BaseModel):
        city: str

        @field_validator('city')
        @classmethod
        def reject(cls, value: str) -> str:
            calls.append('validate')
            raise NotImplementedError('from validator')

    langchain_tool = StructuredTool(
        name='lookup', description='Look up a city.', args_schema=Unimplemented, coroutine=from_coroutine
    )
    with pytest.raises(NotImplementedError, match='from validator'):
        run_output(langchain_tool)
    assert calls == ['validate']


def test_coroutine_that_raises_not_implemented_error():
    """The coroutine's own `NotImplementedError` reaches the caller after one call.

    Not a VCR test: the behavior is local tool dispatch, and `TestModel` reaches it without a provider.
    """
    calls: list[str] = []

    async def coroutine(city: str) -> str:
        calls.append('coroutine')
        raise NotImplementedError('from coroutine')

    langchain_tool = StructuredTool(
        name='lookup', description='Look up a city.', args_schema=CityArgs, coroutine=coroutine
    )
    with pytest.raises(NotImplementedError, match='from coroutine'):
        run_output(langchain_tool)
    assert calls == ['coroutine']


@pytest.mark.parametrize('method', ['run', '_run'])
def test_override_that_calls_langchains_method(method: str):
    """A subclass whose `run` or `_run` does work and then calls LangChain's keeps the error.

    Not a VCR test: the behavior is local tool dispatch, and `TestModel` reaches it without a provider.
    """
    calls: list[str] = []

    class Run(StructuredTool):
        def run(  # pyright: ignore[reportIncompatibleMethodOverride]
            self, tool_input: dict[str, object]
        ) -> object:
            calls.append('override')
            return super().run(tool_input)

    class PrivateRun(StructuredTool):
        def _run(
            self,
            *args: object,
            config: RunnableConfig,
            run_manager: CallbackManagerForToolRun | None = None,
            **kwargs: object,
        ) -> object:
            calls.append('override')
            return super()._run(*args, config=config, run_manager=run_manager, **kwargs)

    tool_class = Run if method == 'run' else PrivateRun
    langchain_tool = tool_class(
        name='lookup', description='Look up a city.', args_schema=CityArgs, coroutine=from_coroutine
    )
    with pytest.raises(NotImplementedError, match='does not support sync invocation'):
        run_output(langchain_tool)
    assert calls == ['override']


def test_func_that_calls_a_coroutine_only_tool():
    """A `func` that hits another tool's `NotImplementedError` is not followed by its own coroutine.

    Not a VCR test: the behavior is local tool dispatch, and `TestModel` reaches it without a provider.
    """
    calls: list[str] = []

    def func(city: str) -> str:
        calls.append('func')
        return async_decorated.run({'city': city})

    langchain_tool = StructuredTool(
        name='lookup', description='Look up a city.', args_schema=CityArgs, func=func, coroutine=from_coroutine
    )
    with pytest.raises(NotImplementedError, match='does not support sync invocation'):
        run_output(langchain_tool)
    assert calls == ['func']


def run_with_added_client(langchain_tool: BaseTool, client: object) -> str:
    hooks = Hooks[object]()

    @hooks.on.before_tool_execute
    async def add_client(
        ctx: RunContext[object], *, call: ToolCallPart, tool_def: ToolDefinition, args: dict[str, object]
    ) -> dict[str, object]:
        return {**args, 'client': client}

    agent = Agent('test', tools=[tool_from_langchain(langchain_tool)], capabilities=[hooks])
    return agent.run_sync('foobar').output


def test_own_run_with_an_object_that_cannot_be_copied():
    """A tool with its own `_run` runs when a hook adds an object that can't be copied.

    Not a VCR test: the behavior is local tool dispatch, and `TestModel` reaches it without a provider.
    """
    langchain_tool = OverridesPrivateRun(
        name='lookup', description='Look up a city.', args_schema=CityArgs, coroutine=from_coroutine
    )
    assert run_with_added_client(langchain_tool, threading.Lock()) == snapshot('{"lookup":"from _run override"}')


def test_coroutine_receives_the_object_a_hook_adds():
    """The coroutine receives the very object that a hook adds.

    Not a VCR test: the behavior is local argument handling, and `TestModel` reaches it without a provider.
    """

    class ClientArgs(BaseModel):
        city: str
        client: object = None

    received: list[object] = []

    async def coroutine(city: str, client: object) -> str:
        received.append(client)
        return 'from coroutine'

    langchain_tool = StructuredTool(
        name='lookup', description='Look up a city.', args_schema=ClientArgs, coroutine=coroutine
    )
    client = threading.Lock()
    assert run_with_added_client(langchain_tool, client) == snapshot('{"lookup":"from coroutine"}')
    assert received[0] is client
