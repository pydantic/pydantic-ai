from __future__ import annotations

from collections.abc import Awaitable
from copy import deepcopy
from traceback import walk_tb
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


def _has_only_coroutine(langchain_tool: LangChainTool) -> bool:
    try:
        return getattr(langchain_tool, 'coroutine', None) is not None and getattr(langchain_tool, 'func', None) is None
    except Exception:
        # A tool that can't be inspected keeps its original error.
        return False


def _raised_inside_langchain(
    langchain_tool: LangChainTool, error: NotImplementedError
) -> TypeIs[_CoroutineOnlyLangChainTool]:
    """Whether `error` is LangChain's own refusal to call the tool synchronously.

    Any other frame under `run()`, such as a validator, a patched method or an override calling `super()`,
    means code that must not be skipped or repeated raised or did work first.
    """
    frames = [frame for frame, _ in walk_tb(error.__traceback__)][1:]  # the first is the caller's
    return bool(frames) and all(frame.f_globals.get('__name__', '').startswith('langchain_core.') for frame in frames)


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
        tool_input = defaults | kwargs
        # Validators can change nested values in place, so `arun()` needs a copy taken before `run()`.
        # A sync tool gets the original objects.
        async_input = deepcopy(tool_input) if _has_only_coroutine(langchain_tool) else None
        try:
            return langchain_tool.run(tool_input)
        except NotImplementedError as e:
            if async_input is None or not _raised_inside_langchain(langchain_tool, e):
                raise
            return langchain_tool.arun(async_input)  # awaited by the tool's caller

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
