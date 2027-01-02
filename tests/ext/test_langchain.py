import functools
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from typing import Any

import pytest
from pydantic.json_schema import JsonSchemaValue

from pydantic_ai import Agent
from pydantic_ai._utils import is_str_dict
from pydantic_ai.ext.langchain import LangChainToolset, tool_from_langchain

from .._inline_snapshot import snapshot


@dataclass
class SimulatedLangChainTool:
    name: str
    description: str
    args: dict[str, dict[str, str]]
    additional_properties_missing: bool = False

    def run(
        self,
        tool_input: str | dict[str, Any],
        verbose: bool | None = None,
        start_color: str | None = 'green',
        color: str | None = 'green',
        callbacks: Any = None,
        *,
        tags: list[str] | None = None,
        metadata: dict[str, Any] | None = None,
        run_name: str | None = None,
        run_id: Any | None = None,
        config: Any | None = None,
        tool_call_id: str | None = None,
        **kwargs: Any,
    ) -> Any:
        if isinstance(tool_input, dict):
            tool_input = dict(sorted(tool_input.items()))
        return f'I was called with {tool_input}'

    def get_input_jsonschema(self) -> JsonSchemaValue:
        if self.additional_properties_missing:
            return {
                'type': 'object',
                'properties': self.args,
            }
        return {
            'type': 'object',
            'properties': self.args,
            'additionalProperties': False,
        }


langchain_tool = SimulatedLangChainTool(
    name='file_search',
    description='Recursively search for files in a subdirectory that match the regex pattern',
    args={
        'dir_path': {
            'default': '.',
            'description': 'Subdirectory to search in.',
            'title': 'Dir Path',
            'type': 'string',
        },
        'pattern': {
            'description': 'Unix shell regex, where * matches everything.',
            'title': 'Pattern',
            'type': 'string',
        },
    },
)


def test_langchain_tool_conversion():
    pydantic_tool = tool_from_langchain(langchain_tool)

    agent = Agent('test', tools=[pydantic_tool], retries={'tools': 7, 'output': 7})
    result = agent.run_sync('foobar')
    assert result.output == snapshot("{\"file_search\":\"I was called with {'dir_path': '.', 'pattern': 'a'}\"}")


def test_langchain_toolset():
    toolset = LangChainToolset([langchain_tool])
    agent = Agent('test', toolsets=[toolset], retries={'tools': 7, 'output': 7})
    result = agent.run_sync('foobar')
    assert result.output == snapshot("{\"file_search\":\"I was called with {'dir_path': '.', 'pattern': 'a'}\"}")


def test_langchain_tool_no_additional_properties():
    langchain_tool = SimulatedLangChainTool(
        name='file_search',
        description='Recursively search for files in a subdirectory that match the regex pattern',
        args={
            'dir_path': {
                'default': '.',
                'description': 'Subdirectory to search in.',
                'title': 'Dir Path',
                'type': 'string',
            },
            'pattern': {
                'description': 'Unix shell regex, where * matches everything.',
                'title': 'Pattern',
                'type': 'string',
            },
        },
        additional_properties_missing=True,
    )
    pydantic_tool = tool_from_langchain(langchain_tool)

    agent = Agent('test', tools=[pydantic_tool], retries={'tools': 7, 'output': 7})
    result = agent.run_sync('foobar')
    assert result.output == snapshot("{\"file_search\":\"I was called with {'dir_path': '.', 'pattern': 'a'}\"}")


def test_langchain_tool_conversion_no_defaults():
    langchain_tool = SimulatedLangChainTool(
        name='file_search',
        description='Recursively search for files in a subdirectory that match the regex pattern',
        args={
            'dir_path': {
                'description': 'Subdirectory to search in.',
                'title': 'Dir Path',
                'type': 'string',
            },
            'pattern': {
                'description': 'Unix shell regex, where * matches everything.',
                'title': 'Pattern',
                'type': 'string',
            },
        },
    )
    pydantic_tool = tool_from_langchain(langchain_tool)

    agent = Agent('test', tools=[pydantic_tool], retries={'tools': 7, 'output': 7})
    result = agent.run_sync('foobar')
    assert result.output == snapshot("{\"file_search\":\"I was called with {'dir_path': 'a', 'pattern': 'a'}\"}")


def test_langchain_tool_conversion_no_required():
    langchain_tool = SimulatedLangChainTool(
        name='file_search',
        description='Recursively search for files in a subdirectory that match the regex pattern',
        args={
            'dir_path': {
                'default': '.',
                'description': 'Subdirectory to search in.',
                'title': 'Dir Path',
                'type': 'string',
            },
            'pattern': {
                'default': '*',
                'description': 'Unix shell regex, where * matches everything.',
                'title': 'Pattern',
                'type': 'string',
            },
        },
    )
    pydantic_tool = tool_from_langchain(langchain_tool)

    agent = Agent('test', tools=[pydantic_tool], retries={'tools': 7, 'output': 7})
    result = agent.run_sync('foobar')
    assert result.output == snapshot("{\"file_search\":\"I was called with {'dir_path': '.', 'pattern': '*'}\"}")


def test_langchain_tool_defaults():
    langchain_tool = SimulatedLangChainTool(
        name='file_search',
        description='Recursively search for files in a subdirectory that match the regex pattern',
        args={
            'dir_path': {
                'default': '.',
                'description': 'Subdirectory to search in.',
                'title': 'Dir Path',
                'type': 'string',
            },
            'pattern': {
                'description': 'Unix shell regex, where * matches everything.',
                'title': 'Pattern',
                'type': 'string',
            },
        },
    )
    pydantic_tool = tool_from_langchain(langchain_tool)

    result = pydantic_tool.function(pattern='something')  # pyright: ignore[reportCallIssue]
    assert result == snapshot("I was called with {'dir_path': '.', 'pattern': 'something'}")


def test_langchain_tool_positional():
    langchain_tool = SimulatedLangChainTool(
        name='file_search',
        description='Recursively search for files in a subdirectory that match the regex pattern',
        args={
            'pattern': {
                'description': 'Unix shell regex, where * matches everything.',
                'title': 'Pattern',
                'type': 'string',
            },
            'dir_path': {
                'default': '.',
                'description': 'Subdirectory to search in.',
                'title': 'Dir Path',
                'type': 'string',
            },
        },
    )
    pydantic_tool = tool_from_langchain(langchain_tool)

    with pytest.raises(AssertionError, match='This should always be called with kwargs'):
        pydantic_tool.function('something')  # pyright: ignore[reportArgumentType]


def test_langchain_tool_default_override():
    langchain_tool = SimulatedLangChainTool(
        name='file_search',
        description='Recursively search for files in a subdirectory that match the regex pattern',
        args={
            'dir_path': {
                'default': '.',
                'description': 'Subdirectory to search in.',
                'title': 'Dir Path',
                'type': 'string',
            },
            'pattern': {
                'description': 'Unix shell regex, where * matches everything.',
                'title': 'Pattern',
                'type': 'string',
            },
        },
    )
    pydantic_tool = tool_from_langchain(langchain_tool)

    result = pydantic_tool.function(pattern='something', dir_path='somewhere')  # pyright: ignore[reportCallIssue]
    assert result == snapshot("I was called with {'dir_path': 'somewhere', 'pattern': 'something'}")


def test_simulated_tool_string_input():
    tool = SimulatedLangChainTool(
        name='file_search',
        description='Recursively search for files in a subdirectory that match the regex pattern',
        args={
            'dir_path': {
                'default': '.',
                'description': 'Subdirectory to search in.',
                'title': 'Dir Path',
                'type': 'string',
            },
            'pattern': {
                'description': 'Unix shell regex, where * matches everything.',
                'title': 'Pattern',
                'type': 'string',
            },
        },
    )
    result = tool.run('this string argument')
    assert result == snapshot('I was called with this string argument')


async def from_coroutine(tool_input: dict[str, object]) -> str:
    return 'from coroutine'


def from_func(tool_input: dict[str, object]) -> str:
    return 'from func'


@dataclass
class SimulatedStructuredTool(SimulatedLangChainTool):
    """Stands in for LangChain's `StructuredTool`, whose `run()` raises when there is no `func`."""

    func: Callable[[dict[str, object]], str] | None = None
    coroutine: Callable[[dict[str, object]], Awaitable[str]] | None = from_coroutine

    def run(self, *args: object, **kwargs: object) -> str:
        return self._run(*args)

    def _run(self, *args: object) -> str:
        if self.func is None:
            raise NotImplementedError('StructuredTool does not support sync invocation.')
        tool_input = args[0]
        assert is_str_dict(tool_input)
        return self.func(tool_input)

    async def arun(self, tool_input: dict[str, object]) -> str:
        assert self.coroutine is not None
        return await self.coroutine(tool_input)


# The adapter tells LangChain's own methods apart by the module of the class that defines them.
SimulatedStructuredTool.__module__ = 'langchain_core.tools.simulated'
SimulatedStructuredTool.run.__module__ = 'langchain_core.tools.simulated'


class OverridesRun(SimulatedStructuredTool):
    def run(self, *args: object, **kwargs: object) -> str:
        return 'from override'


class OverridesPrivateRun(SimulatedStructuredTool):
    def _run(self, *args: object) -> str:
        return 'from override'


class WrapsRun(SimulatedStructuredTool):
    def run(self, *args: object, **kwargs: object) -> str:
        return 'from override'


functools.update_wrapper(WrapsRun.run, SimulatedStructuredTool.run)


class OutsideLangChain(SimulatedLangChainTool):
    """A tool class from outside LangChain whose `coroutine` can't be read."""

    @property
    def coroutine(self) -> object:
        raise RuntimeError('no coroutine')

    def run(self, *args: object, **kwargs: object) -> str:
        return 'from override'


class UnreadableCoroutine(SimulatedStructuredTool):
    """Keeps LangChain's `run()` and `_run()`, with a `coroutine` that can't be read."""

    def __getattribute__(self, name: str) -> object:
        if name == 'coroutine':
            raise RuntimeError('no coroutine')
        return super().__getattribute__(name)


def simulated_output(tool: SimulatedLangChainTool) -> str:
    agent = Agent('test', tools=[tool_from_langchain(tool)])
    return agent.run_sync('foobar').output


CITY_ARGS = {'city': {'title': 'City', 'type': 'string'}}


def test_coroutine_only_tool_is_awaited():
    """A tool with only a coroutine is awaited, directly and through `LangChainToolset`.

    Not a VCR test: the behavior is local tool dispatch, and `TestModel` reaches it without a provider.
    """
    tool = SimulatedStructuredTool(name='lookup', description='Look up a city.', args=CITY_ARGS)
    assert simulated_output(tool) == '{"lookup":"from coroutine"}'

    agent = Agent('test', toolsets=[LangChainToolset([tool])])
    assert agent.run_sync('foobar').output == '{"lookup":"from coroutine"}'


@pytest.mark.parametrize('tool_class', [OverridesRun, OverridesPrivateRun, WrapsRun, OutsideLangChain])
def test_tool_with_its_own_run_is_called_synchronously(tool_class: type[SimulatedLangChainTool]):
    """A tool class with its own `run` or `_run` keeps it.

    Not a VCR test: the behavior is local tool dispatch, and `TestModel` reaches it without a provider.
    """
    tool = tool_class(name='lookup', description='Look up a city.', args=CITY_ARGS)
    assert simulated_output(tool) == '{"lookup":"from override"}'


@pytest.mark.parametrize('method', ['run', '_run'])
def test_method_replaced_on_the_instance_is_called(method: str):
    """A `run` or `_run` set on one instance keeps the sync path.

    Not a VCR test: the behavior is local tool dispatch, and `TestModel` reaches it without a provider.
    """
    tool = SimulatedStructuredTool(name='lookup', description='Look up a city.', args=CITY_ARGS)

    def replacement(*args: object, **kwargs: object) -> str:
        return 'from replacement'

    object.__setattr__(tool, method, replacement)
    assert simulated_output(tool) == '{"lookup":"from replacement"}'


def test_func_assigned_after_wrapping_is_called():
    """Which path to take is decided on each call.

    Not a VCR test: the behavior is local tool dispatch, and `TestModel` reaches it without a provider.
    """
    tool = SimulatedStructuredTool(name='lookup', description='Look up a city.', args=CITY_ARGS)
    agent = Agent('test', tools=[tool_from_langchain(tool)])
    tool.func = from_func
    assert agent.run_sync('foobar').output == '{"lookup":"from func"}'


def test_tool_with_func_and_coroutine_is_called_synchronously():
    """A tool with both `func` and a coroutine uses `func`.

    Not a VCR test: the behavior is local tool dispatch, and `TestModel` reaches it without a provider.
    """
    tool = SimulatedStructuredTool(name='lookup', description='Look up a city.', args=CITY_ARGS, func=from_func)
    assert simulated_output(tool) == '{"lookup":"from func"}'


def test_unreadable_coroutine_keeps_the_sync_path():
    """An attribute that raises on reading leaves the call on `run()`.

    Not a VCR test: the behavior is local tool dispatch, and `TestModel` reaches it without a provider.
    """
    tool = UnreadableCoroutine(name='lookup', description='Look up a city.', args=CITY_ARGS, func=from_func)
    assert simulated_output(tool) == '{"lookup":"from func"}'


class RaisingRun(SimulatedStructuredTool):
    def run(self, *args: object, **kwargs: object) -> str:
        raise NotImplementedError('from the tool')


class RaisingPrivateRun(SimulatedStructuredTool):
    def _run(self, *args: object) -> str:
        raise NotImplementedError('from the tool')


class RaisingOutsideLangChain(SimulatedLangChainTool):
    def run(self, *args: object, **kwargs: object) -> str:
        raise NotImplementedError('from the tool')


@pytest.mark.parametrize('tool_class', [RaisingRun, RaisingPrivateRun, RaisingOutsideLangChain, UnreadableCoroutine])
def test_not_implemented_error_is_kept(tool_class: type[SimulatedLangChainTool]):
    """A `NotImplementedError` that LangChain's own sync path did not raise, or from a tool that can't be inspected, is re-raised.

    Not a VCR test: the behavior is local tool dispatch, and `TestModel` reaches it without a provider.
    """
    tool = tool_class(name='lookup', description='Look up a city.', args=CITY_ARGS)
    message = 'from the tool' if tool_class is not UnreadableCoroutine else 'does not support sync invocation'
    with pytest.raises(NotImplementedError, match=message):
        simulated_output(tool)


@pytest.mark.parametrize('method', ['run', '_run'])
def test_not_implemented_error_from_a_replaced_method_is_kept(method: str):
    """A `run` or `_run` set on one instance keeps the error it raises.

    Not a VCR test: the behavior is local tool dispatch, and `TestModel` reaches it without a provider.
    """
    tool = SimulatedStructuredTool(name='lookup', description='Look up a city.', args=CITY_ARGS)

    def replacement(*args: object, **kwargs: object) -> str:
        raise NotImplementedError('from replacement')

    object.__setattr__(tool, method, replacement)
    with pytest.raises(NotImplementedError, match='from replacement'):
        simulated_output(tool)


def test_func_that_raises_not_implemented_error_is_called_once():
    """A tool with a `func` that raises is not run a second time through its coroutine.

    Not a VCR test: the behavior is local tool dispatch, and `TestModel` reaches it without a provider.
    """
    calls: list[str] = []

    def func(tool_input: dict[str, object]) -> str:
        calls.append('func')
        raise NotImplementedError('from func')

    tool = SimulatedStructuredTool(name='lookup', description='Look up a city.', args=CITY_ARGS, func=func)
    with pytest.raises(NotImplementedError, match='from func'):
        simulated_output(tool)
    assert calls == ['func']


def test_coroutine_that_raises_not_implemented_error_is_called_once():
    """The coroutine's own `NotImplementedError` reaches the caller after one call.

    Not a VCR test: the behavior is local tool dispatch, and `TestModel` reaches it without a provider.
    """
    calls: list[str] = []

    async def coroutine(tool_input: dict[str, object]) -> str:
        calls.append('coroutine')
        raise NotImplementedError('from coroutine')

    tool = SimulatedStructuredTool(name='lookup', description='Look up a city.', args=CITY_ARGS, coroutine=coroutine)
    with pytest.raises(NotImplementedError, match='from coroutine'):
        simulated_output(tool)
    assert calls == ['coroutine']


class MutatesInput(SimulatedStructuredTool):
    def _parse_input(self, tool_input: dict[str, object]) -> None:
        tool_input['city'] = f'{tool_input["city"]}!'

    def run(self, *args: object, **kwargs: object) -> str:
        tool_input = args[0]
        assert is_str_dict(tool_input)
        self._parse_input(tool_input)
        return super().run(*args, **kwargs)


MutatesInput.run.__module__ = MutatesInput.__module__ = 'langchain_core.tools.simulated'


async def echo(tool_input: dict[str, object]) -> str:
    return repr(tool_input)


def test_arun_receives_input_that_run_did_not_modify():
    """Changes that `run()` makes to its input do not reach `arun()`.

    Not a VCR test: the behavior is local tool dispatch, and `TestModel` reaches it without a provider.
    """
    tool = MutatesInput(name='lookup', description='Look up a city.', args=CITY_ARGS, coroutine=echo)
    assert simulated_output(tool) == snapshot('{"lookup":"{\'city\': \'a\'}"}')
