"""Fixtures for the Agent Control contract suite: the cross-language vectors in `spec/`.

The modules in this directory are unit tests rather than VCR tests: they pin the pure parse, apply and
baseline functions the adapter delegates to (`AgentConfig`, `apply_instructions`, `apply_settings`,
`apply_tool_definitions`, `build_baseline`), which build no provider request a cassette could record.
"""

from __future__ import annotations

import pathlib
from typing import NotRequired

import pytest
from pydantic import JsonValue, TypeAdapter
from typing_extensions import TypedDict

SPEC = pathlib.Path(__file__).parent / 'spec'
"""The cross-language vectors both cores are tested against; see `spec/README.md` beside them."""


class Vector(TypedDict):
    """One case of a spec file: its name, what the core is given, and what it has to answer."""

    name: str
    input: JsonValue
    expected: JsonValue


class BaselineVector(Vector):
    warnings: NotRequired[list[str]]


class ConfigParsingVector(Vector):
    warnings: list[str]
    unrecognized_settings: NotRequired[list[str]]


class AgentNameVector(TypedDict):
    name: str
    input: str
    variable_name: NotRequired[str]
    error: NotRequired[str]
    warning: NotRequired[str]


def _read(name: str) -> str:
    return (SPEC / name).read_text()


def expand_repeats(value: JsonValue) -> JsonValue:
    """Expand the vector files' `{repeat, times}` shorthand, which keeps the 64 KiB cases readable."""
    match value:
        case {'repeat': str(text), 'times': int(times)} if len(value) == 2:
            return text * times
        case dict():
            return {key: expand_repeats(item) for key, item in value.items()}
        case list():
            return [expand_repeats(item) for item in value]
        case _:
            return value


@pytest.fixture(scope='session')
def agent_name_vectors() -> list[AgentNameVector]:
    return TypeAdapter(list[AgentNameVector]).validate_json(_read('agent-name.json'))


@pytest.fixture(scope='session')
def baseline_vectors() -> list[BaselineVector]:
    return TypeAdapter(list[BaselineVector]).validate_json(_read('baseline.json'))


@pytest.fixture(scope='session')
def config_parsing_vectors() -> list[ConfigParsingVector]:
    return TypeAdapter(list[ConfigParsingVector]).validate_json(_read('config-parsing.json'))


@pytest.fixture(scope='session')
def instructions_apply_vectors() -> list[Vector]:
    return TypeAdapter(list[Vector]).validate_json(_read('instructions-apply.json'))


@pytest.fixture(scope='session')
def tools_apply_vectors() -> list[Vector]:
    return TypeAdapter(list[Vector]).validate_json(_read('tools-apply.json'))


@pytest.fixture(scope='session')
def settings_apply_vectors() -> list[Vector]:
    return TypeAdapter(list[Vector]).validate_json(_read('settings-apply.json'))
