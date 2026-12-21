"""Tests for TemplateStr and template resolution in Agent.from_spec."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any, TypeVar

import pytest
from pydantic import TypeAdapter

pytest.importorskip('pydantic_handlebars', reason='pydantic-handlebars not installed')

from pydantic_ai import Agent, TemplateStr
from pydantic_ai._run_context import RunContext
from pydantic_ai._template import validate_from_spec_args
from pydantic_ai.capabilities.abstract import AbstractCapability
from pydantic_ai.messages import ModelRequest
from pydantic_ai.models.test import TestModel
from pydantic_ai.result import RunUsage

from .conftest import message


@dataclass
class MyDeps:
    name: str
    age: int = 25


def _make_run_context(deps: Any) -> RunContext[Any]:
    return RunContext(deps=deps, model=TestModel(), usage=RunUsage(), prompt=None, messages=[])


# --- TemplateStr construction and rendering ---


class TestTemplateStr:
    def test_construct_with_deps_type(self) -> None:
        t = TemplateStr('Hello {{name}}', deps_type=MyDeps)
        assert repr(t) == "TemplateStr('Hello {{name}}')"
        assert str(t) == 'Hello {{name}}'

    def test_construct_with_deps_schema(self) -> None:
        schema = {'type': 'object', 'properties': {'name': {'type': 'string'}}, 'required': ['name']}
        t = TemplateStr('Hello {{name}}', deps_schema=schema)
        assert repr(t) == "TemplateStr('Hello {{name}}')"

    def test_construct_without_deps(self) -> None:
        t = TemplateStr('Hello {{name}}')
        assert repr(t) == "TemplateStr('Hello {{name}}')"

    def test_render_with_typed_deps(self) -> None:
        t = TemplateStr('Hello {{name}}, age {{age}}', deps_type=MyDeps)
        ctx = _make_run_context(MyDeps(name='Alice', age=30))
        assert t(ctx) == 'Hello Alice, age 30'

    def test_render_with_schema_deps(self) -> None:
        schema = {'type': 'object', 'properties': {'name': {'type': 'string'}}, 'required': ['name']}
        t = TemplateStr('Hello {{name}}', deps_schema=schema)
        ctx = _make_run_context(MyDeps(name='Bob'))
        assert t(ctx) == 'Hello Bob'

    def test_render_without_deps(self) -> None:
        t = TemplateStr('Hello {{name}}')
        ctx = _make_run_context({'name': 'Charlie'})
        assert t(ctx) == 'Hello Charlie'

    def test_render_no_deps_no_placeholders(self) -> None:
        t = TemplateStr('Hello world')
        ctx = _make_run_context(None)
        assert t(ctx) == 'Hello world'

    def test_invalid_field_with_deps_type(self) -> None:
        with pytest.raises(Exception):
            TemplateStr('Hello {{nonexistent}}', deps_type=MyDeps)

    def test_invalid_field_with_deps_schema(self) -> None:
        schema = {'type': 'object', 'properties': {'name': {'type': 'string'}}, 'required': ['name']}
        with pytest.raises(Exception):
            TemplateStr('Hello {{nonexistent}}', deps_schema=schema)


# --- Pydantic validation (__get_pydantic_core_schema__) ---


TemplateStrOrStr = TemplateStr[Any] | str


class TestTemplateStrPydanticValidation:
    def test_template_string_becomes_template_str(self) -> None:
        ta: TypeAdapter[TemplateStrOrStr] = TypeAdapter(TemplateStrOrStr)
        result = ta.validate_python('Hello {{name}}', context={'deps_type': MyDeps})
        assert isinstance(result, TemplateStr)
        assert repr(result) == "TemplateStr('Hello {{name}}')"

    def test_plain_string_stays_str(self) -> None:
        ta: TypeAdapter[TemplateStrOrStr] = TypeAdapter(TemplateStrOrStr)
        result = ta.validate_python('Hello world', context={'deps_type': MyDeps})
        assert isinstance(result, str)
        assert result == 'Hello world'

    def test_template_str_passthrough(self) -> None:
        ta: TypeAdapter[TemplateStrOrStr] = TypeAdapter(TemplateStrOrStr)
        original = TemplateStr('Hello {{name}}', deps_type=MyDeps)
        result = ta.validate_python(original, context={'deps_type': MyDeps})
        assert result is original

    def test_list_of_templates_and_strings(self) -> None:
        ta: TypeAdapter[list[TemplateStrOrStr]] = TypeAdapter(list[TemplateStrOrStr])
        result = ta.validate_python(['Hello {{name}}', 'plain text'], context={'deps_type': MyDeps})
        assert isinstance(result[0], TemplateStr)
        assert isinstance(result[1], str)

    def test_serialization_round_trip(self) -> None:
        ta: TypeAdapter[TemplateStrOrStr] = TypeAdapter(TemplateStrOrStr)
        t = ta.validate_python('Hello {{name}}', context={'deps_type': MyDeps})
        serialized = ta.dump_python(t)
        assert serialized == 'Hello {{name}}'

    def test_without_context(self) -> None:
        """TemplateStr validation without context still compiles (no deps_type)."""
        ta: TypeAdapter[TemplateStrOrStr] = TypeAdapter(TemplateStrOrStr)
        result = ta.validate_python('Hello {{name}}')
        assert isinstance(result, TemplateStr)


# --- validate_from_spec_args ---


@dataclass
class _TemplateCap(AbstractCapability[Any]):
    """Test capability with TemplateStr in from_spec hints."""

    text: TemplateStr[Any] | str = ''

    @classmethod
    def from_spec(cls, text: TemplateStr[Any] | str = '') -> _TemplateCap:
        return cls(text=text)  # pragma: lax no cover


@dataclass
class _ContainerTemplateCap(AbstractCapability[Any]):
    """Test capability with templates in abstract containers in its `from_spec` hints."""

    lines: Sequence[TemplateStr[Any] | str] = ()
    named: Mapping[str, TemplateStr[Any] | str] = field(default_factory=dict[str, TemplateStr[Any] | str])

    @classmethod
    def from_spec(
        cls, lines: Sequence[TemplateStr[Any] | str], named: Mapping[str, TemplateStr[Any] | str]
    ) -> _ContainerTemplateCap:
        return cls(lines=lines, named=named)


@dataclass
class _CallableOrTemplateCap(AbstractCapability[Any]):
    """Test capability whose `from_spec` takes a template or a callable for the same parameter."""

    prompt: TemplateStr[Any] | str | Callable[..., str] = ''
    lines: list[TemplateStr[Any] | str] | Callable[..., str] = field(default_factory=list[TemplateStr[Any] | str])

    @classmethod
    def from_spec(
        cls,
        prompt: TemplateStr[Any] | str | Callable[..., str] = '',
        lines: list[TemplateStr[Any] | str] | Callable[..., str] | None = None,
    ) -> _CallableOrTemplateCap:
        return cls(prompt=prompt, lines=lines or [])


CapT = TypeVar('CapT', bound=AbstractCapability[Any])


def _load_with_deps(cls: type[CapT], arguments: dict[str, Any]) -> CapT:
    agent = Agent.from_spec(
        {'model': 'test', 'capabilities': [{cls.__name__: arguments}]},
        deps_type=MyDeps,
        custom_capability_types=[cls],
    )
    return next(c for c in agent.root_capability.capabilities if isinstance(c, cls))


class TestTemplatesInSpecArguments:
    def test_resolves_template_beside_a_callable(self) -> None:
        """A `Callable` member keeps other values as given, but a string is still compiled into a template."""
        capability = _load_with_deps(_CallableOrTemplateCap, {'prompt': 'Hello {{name}}', 'lines': ['Hello {{name}}']})
        assert isinstance(capability.prompt, TemplateStr)
        # Also when the template is inside a container that shares the hint with the `Callable`.
        assert isinstance(capability.lines, list)
        assert isinstance(capability.lines[0], TemplateStr)

    def test_resolves_templates_in_abstract_containers(self) -> None:
        """A `Sequence` or `Mapping` of templates gets its strings compiled, as a `list` or `dict` of them does."""
        capability = _load_with_deps(
            _ContainerTemplateCap, {'lines': ['Hello {{name}}'], 'named': {'a': 'Hello {{name}}'}}
        )
        assert isinstance(capability.lines[0], TemplateStr)
        assert isinstance(capability.named['a'], TemplateStr)


class TestValidateFromSpecArgs:
    def test_resolves_template_in_positional_arg(self) -> None:
        ctx: dict[str, Any] = {'deps_type': MyDeps}
        args, _kwargs = validate_from_spec_args(_TemplateCap, ('Hello {{name}}',), {}, ctx)
        assert len(args) == 1
        assert isinstance(args[0], TemplateStr)

    def test_resolves_template_in_keyword_arg(self) -> None:
        ctx: dict[str, Any] = {'deps_type': MyDeps}
        _args, kwargs = validate_from_spec_args(_TemplateCap, (), {'text': 'Hello {{name}}'}, ctx)
        assert isinstance(kwargs['text'], TemplateStr)

    def test_plain_string_unchanged(self) -> None:
        ctx: dict[str, Any] = {'deps_type': MyDeps}
        args, _kwargs = validate_from_spec_args(_TemplateCap, ('Hello world',), {}, ctx)
        assert args == ('Hello world',)
        assert isinstance(args[0], str)
        assert not isinstance(args[0], TemplateStr)

    def test_no_template_str_in_hints_is_noop(self) -> None:
        """Capabilities without TemplateStr in from_spec hints are unchanged."""

        @dataclass
        class PlainCap(AbstractCapability):
            value: str = ''

            @classmethod
            def from_spec(cls, value: str = '') -> PlainCap:
                return cls(value=value)  # pragma: lax no cover

        ctx: dict[str, Any] = {'deps_type': MyDeps}
        args, _kwargs = validate_from_spec_args(PlainCap, ('Hello {{name}}',), {}, ctx)
        # Should not be converted since the hint is `str`, not `TemplateStr | str`
        assert args == ('Hello {{name}}',)
        assert isinstance(args[0], str)

    def test_with_deps_schema(self) -> None:
        schema = {'type': 'object', 'properties': {'name': {'type': 'string'}}, 'required': ['name']}
        ctx: dict[str, Any] = {'deps_schema': schema}
        args, _kwargs = validate_from_spec_args(_TemplateCap, ('Hello {{name}}',), {}, ctx)
        assert isinstance(args[0], TemplateStr)


# --- Agent.from_spec with deps_type / deps_schema ---


class TestAgentFromSpecDeps:
    def test_from_spec_with_deps_type(self) -> None:
        agent = Agent.from_spec(
            {'model': 'test', 'instructions': 'Hello {{name}}'},
            deps_type=MyDeps,
        )
        assert agent.model is not None

    def test_from_spec_with_deps_schema(self) -> None:
        agent = Agent.from_spec(
            {
                'model': 'test',
                'deps_schema': {
                    'type': 'object',
                    'properties': {'name': {'type': 'string'}},
                    'required': ['name'],
                },
                'instructions': 'Hello {{name}}',
            },
        )
        assert agent.model is not None

    def test_from_spec_plain_string_no_deps(self) -> None:
        """Plain strings work without deps_type."""
        agent = Agent.from_spec(
            {'model': 'test', 'instructions': 'Hello world'},
        )
        assert agent.model is not None

    def test_from_spec_template_instructions_stored(self) -> None:
        """Template instructions are stored as TemplateStr, not plain strings."""
        agent: Agent[Any, str] = Agent.from_spec(
            {'model': 'test', 'instructions': 'Hello {{name}}'},
            deps_type=MyDeps,
        )
        # Instructions with templates are stored as TemplateStr
        assert isinstance(agent._instructions[0].instruction, TemplateStr)  # pyright: ignore[reportPrivateUsage]

    def test_from_spec_without_deps_type_returns_agent_none(self) -> None:
        """Without deps_type, from_spec returns Agent[object, str]."""
        agent = Agent.from_spec({'model': 'test'})
        assert agent._deps_type is type(None)  # pyright: ignore[reportPrivateUsage]

    def test_from_spec_with_deps_type_sets_deps(self) -> None:
        agent: Agent[Any, str] = Agent.from_spec({'model': 'test'}, deps_type=MyDeps)
        assert agent._deps_type is MyDeps  # pyright: ignore[reportPrivateUsage]


# --- Integration: full agent run with templated instructions ---


async def test_agent_run_with_template_instructions() -> None:
    """Full integration: run an agent with templated instructions and verify they render."""
    agent: Agent[MyDeps, str] = Agent.from_spec(
        {'model': 'test', 'instructions': 'You are helping {{name}}, age {{age}}.'},
        deps_type=MyDeps,
    )
    result = await agent.run('hi', deps=MyDeps(name='Alice', age=30))
    # The rendered instructions should appear in the first model request
    first_request = message(result.all_messages(), ModelRequest)
    assert first_request.instructions == 'You are helping Alice, age 30.'


# --- AgentSpec top-level template fields ---


class TestAgentSpecTemplateFields:
    def test_spec_instructions_template(self) -> None:
        """Top-level instructions in spec support template strings."""
        agent: Agent[MyDeps, str] = Agent.from_spec(
            {'model': 'test', 'instructions': 'Hello {{name}}'},
            deps_type=MyDeps,
        )
        instructions = [sourced.instruction for sourced in agent._instructions]  # pyright: ignore[reportPrivateUsage]
        assert len(instructions) == 1
        assert isinstance(instructions[0], TemplateStr)

    def test_spec_instructions_plain_string(self) -> None:
        """Plain strings in spec instructions stay as plain strings."""
        agent = Agent.from_spec({'model': 'test', 'instructions': 'Hello world'})
        instructions = [sourced.instruction for sourced in agent._instructions]  # pyright: ignore[reportPrivateUsage]
        assert len(instructions) == 1
        assert isinstance(instructions[0], str)
        assert not isinstance(instructions[0], TemplateStr)

    def test_spec_instructions_list_with_templates(self) -> None:
        """List of instructions can mix templates and plain strings."""
        agent: Agent[MyDeps, str] = Agent.from_spec(
            {'model': 'test', 'instructions': ['Hello {{name}}', 'Be helpful']},
            deps_type=MyDeps,
        )
        instructions = [sourced.instruction for sourced in agent._instructions]  # pyright: ignore[reportPrivateUsage]
        assert len(instructions) == 2
        assert isinstance(instructions[0], TemplateStr)
        assert isinstance(instructions[1], str)
        assert not isinstance(instructions[1], TemplateStr)

    def test_spec_description_template(self) -> None:
        """Top-level description in spec supports template strings."""
        agent: Agent[MyDeps, str] = Agent.from_spec(
            {'model': 'test', 'description': 'Agent for {{name}}'},
            deps_type=MyDeps,
        )
        # Property returns raw template source
        assert agent.description == 'Agent for {{name}}'
        # Internal storage is TemplateStr
        assert isinstance(agent._description, TemplateStr)  # pyright: ignore[reportPrivateUsage]

    def test_spec_description_plain_string(self) -> None:
        """Plain string descriptions stay as plain strings."""
        agent = Agent.from_spec({'model': 'test', 'description': 'A helpful agent'})
        assert agent.description == 'A helpful agent'
        assert isinstance(agent._description, str)  # pyright: ignore[reportPrivateUsage]

    async def test_spec_instructions_template_renders_at_runtime(self) -> None:
        """Template instructions from spec render correctly at runtime."""
        agent: Agent[MyDeps, str] = Agent.from_spec(
            {'model': 'test', 'instructions': 'You are {{name}}'},
            deps_type=MyDeps,
        )
        result = await agent.run('hi', deps=MyDeps(name='Alice', age=30))
        first_request = message(result.all_messages(), ModelRequest)
        assert first_request.instructions == 'You are Alice'


class TestTemplateStrRender:
    def test_render_with_deps(self) -> None:
        t: TemplateStr[MyDeps] = TemplateStr('Hello {{name}}', deps_type=MyDeps)
        assert t.render(MyDeps(name='Alice', age=30)) == 'Hello Alice'

    def test_render_without_deps(self) -> None:
        t: TemplateStr[Any] = TemplateStr('Hello world')
        assert t.render() == 'Hello world'

    def test_render_matches_call(self) -> None:
        t: TemplateStr[MyDeps] = TemplateStr('Hello {{name}}', deps_type=MyDeps)
        deps = MyDeps(name='Bob', age=25)
        ctx = _make_run_context(deps)
        assert t.render(deps) == t(ctx)

    def test_render_with_non_dict_deps(self) -> None:
        """When deps dump to a non-dict value, render falls through to no-context render."""
        t: TemplateStr[Any] = TemplateStr('Static text')
        # A string dumps to a string (not a dict), so the template renders without context
        result = t.render('some string deps')
        assert result == 'Static text'


@dataclass
class _MixedCap(AbstractCapability[Any]):
    """Capability with both TemplateStr and non-TemplateStr params in from_spec."""

    label: str = ''
    template: str = ''

    @classmethod
    def from_spec(cls, label: str, template: TemplateStr[Any] | str = '') -> _MixedCap:
        return cls(label=label, template=str(template))  # pragma: lax no cover


class TestValidateFromSpecArgsMixedParams:
    def test_skips_non_template_params_in_mixed_signature(self) -> None:
        """When from_spec has both TemplateStr and non-TemplateStr params, non-template params are skipped."""
        ctx: dict[str, Any] = {'deps_type': MyDeps}
        args, _kwargs = validate_from_spec_args(_MixedCap, ('my-label', 'Hello {{name}}'), {}, ctx)
        # label (str hint) should be unchanged
        assert args[0] == 'my-label'
        assert isinstance(args[0], str)
        assert not isinstance(args[0], TemplateStr)
        # template (TemplateStr | str hint) should be converted
        assert isinstance(args[1], TemplateStr)

    def test_omitted_template_param_is_skipped(self) -> None:
        """When a TemplateStr param is omitted (has a default), it's left alone."""
        ctx: dict[str, Any] = {'deps_type': MyDeps}
        args, kwargs = validate_from_spec_args(_MixedCap, ('my-label',), {}, ctx)
        # Only the positional label was passed; template was omitted entirely
        assert args == ('my-label',)
        assert kwargs == {}


class TestTemplateStrDescription:
    async def test_agent_run_with_template_description(self) -> None:
        """Agent with TemplateStr description renders it during run (for OTel span attributes)."""
        from pydantic_ai import Agent

        agent: Agent[MyDeps, str] = Agent.from_spec(
            {'model': 'test', 'description': 'Helper for {{name}}'},
            deps_type=MyDeps,
        )
        assert isinstance(agent._description, TemplateStr)  # pyright: ignore[reportPrivateUsage]
        # Running the agent triggers description rendering in span attributes
        result = await agent.run('hi', deps=MyDeps(name='Alice', age=30))
        assert result.output == 'success (no tool calls)'
