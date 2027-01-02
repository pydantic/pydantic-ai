from __future__ import annotations

from collections.abc import Awaitable
from typing import Any, Protocol

from pydantic.json_schema import JsonSchemaValue
from typing_extensions import TypeIs

from pydantic_ai import FunctionToolset
from pydantic_ai.tools import Tool


class LangChainTool(Protocol):
    # args are like
    # {'dir_path': {'default': '.', 'description': 'Subdirectory to search in.', 'title': 'Dir Path', 'type': 'string'},
    #  'pattern': {'description': 'Unix shell regex, where * matches everything.', 'title': 'Pattern', 'type': 'string'}}
    @property
    def args(self) -> dict[str, JsonSchemaValue]: ...

    def get_input_jsonschema(self) -> JsonSchemaValue: ...

    @property
    def name(self) -> str: ...

    @property
    def description(self) -> str: ...

    def run(self, *args: Any, **kwargs: Any) -> str: ...


class _CoroutineOnlyLangChainTool(LangChainTool, Protocol):
    def arun(self, tool_input: dict[str, object]) -> Awaitable[object]: ...


def _is_coroutine_only_tool(langchain_tool: LangChainTool) -> TypeIs[_CoroutineOnlyLangChainTool]:
    """Whether the `NotImplementedError` from this tool's `run()` is LangChain saying the tool has no sync path."""
    try:
        for name in ('run', '_run'):
            # Check the defining class's module, not the method's (`functools.wraps` copies that onto an
            # override), and by name so that LangChain is never imported. Nothing is read from the instance
            # unless the class's method is LangChain's.
            owner = next((cls for cls in type(langchain_tool).__mro__ if name in vars(cls)), None)
            if owner is None or not owner.__module__.startswith('langchain_core.'):
                return False
            # A replacement set on the instance may have done work before raising.
            if getattr(langchain_tool, name) != vars(owner)[name].__get__(langchain_tool):
                return False
        return getattr(langchain_tool, 'coroutine', None) is not None and getattr(langchain_tool, 'func', None) is None
    except Exception:
        # A tool that can't be inspected keeps its original error.
        return False


__all__ = ('tool_from_langchain', 'LangChainToolset')


def tool_from_langchain(langchain_tool: LangChainTool) -> Tool:
    """Creates a Pydantic AI tool proxy from a LangChain tool.

    Args:
        langchain_tool: The LangChain tool to wrap.

    Returns:
        A Pydantic AI tool that corresponds to the LangChain tool.
    """
    function_name = langchain_tool.name
    function_description = langchain_tool.description
    inputs = langchain_tool.args.copy()
    required = sorted({name for name, detail in inputs.items() if 'default' not in detail})
    schema: JsonSchemaValue = langchain_tool.get_input_jsonschema()
    if 'additionalProperties' not in schema:
        schema['additionalProperties'] = False
    if required:
        schema['required'] = required

    defaults = {name: detail['default'] for name, detail in inputs.items() if 'default' in detail}

    # restructures the arguments to match langchain tool run
    def proxy(*args: Any, **kwargs: Any) -> object:
        assert not args, 'This should always be called with kwargs'
        # `run()` can modify the dict it receives, so each call gets its own.
        try:
            return langchain_tool.run(defaults | kwargs)
        except NotImplementedError:
            if not _is_coroutine_only_tool(langchain_tool):
                raise
            return langchain_tool.arun(defaults | kwargs)  # awaited by the tool's caller

    return Tool.from_schema(
        function=proxy,
        name=function_name,
        description=function_description,
        json_schema=schema,
    )


class LangChainToolset(FunctionToolset):
    """A toolset that wraps LangChain tools."""

    def __init__(self, tools: list[LangChainTool], *, id: str | None = None):
        super().__init__([tool_from_langchain(tool) for tool in tools], id=id)
