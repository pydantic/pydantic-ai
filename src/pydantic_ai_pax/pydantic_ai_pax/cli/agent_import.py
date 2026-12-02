"""Resolve `--agent MODULE:ATTR`, or an agent spec file, to a Pydantic AI agent instance."""

import importlib
import sys
from importlib.util import find_spec
from pathlib import Path
from types import NoneType, UnionType
from typing import Any, Union, get_args, get_origin

import yaml
from pydantic import ValidationError

from pydantic_ai import Agent
from pydantic_ai.agent import AbstractAgent
from pydantic_ai.exceptions import UserError

SPEC_SUFFIXES = ('.yaml', '.yml', '.json')
"""File extensions `--agent` reads as an [agent spec](https://pydantic.dev/docs/ai/core-concepts/agent-spec/)."""


def import_agent(path: str) -> AbstractAgent[None, object]:
    """Import `MODULE:ATTR`, or load an agent spec file, and return the agent instance it names.

    A path ending in `.yaml`, `.yml`, or `.json` is an agent spec, built with `Agent.from_file`.
    The agent runs with `deps=None`, so one whose `deps_type` needs deps is refused here,
    before any model request.

    The launch directory is appended to `sys.path`, after installed packages, only when nothing installed has the
    module's top-level name, so a module there resolves without installing it and an installed agent's later
    imports cannot resolve to it. A launch directory module whose top-level name is also installed resolves
    against the installed package instead, so it usually fails with "module not found".
    (`python -m pydantic_ai_pax` already puts it first, as for any script.)
    """
    agent = _from_spec_file(path) if Path(path).suffix.lower() in SPEC_SUFFIXES else _from_module(path)
    return _without_deps(path, agent)


def _from_module(path: str) -> AbstractAgent[None, object]:
    """The agent instance `MODULE:ATTR` names."""
    module_name, _, attr = path.partition(':')
    if not module_name or not attr:
        raise ValueError(
            '--agent expects MODULE:ATTR, for example pydantic_ai.main:my_cool_agent, '
            f'or a YAML or JSON agent spec file; got {path!r}'
        )
    top_level = module_name.partition('.')[0]
    cwd = str(Path.cwd())
    if top_level not in sys.modules and find_spec(top_level) is None and cwd not in sys.path:
        sys.path.append(cwd)
    try:
        module = importlib.import_module(module_name)
    except ModuleNotFoundError as exc:
        if exc.name is not None and (module_name == exc.name or module_name.startswith(f'{exc.name}.')):
            raise ImportError(f'--agent {path}: module {module_name!r} not found') from exc
        raise
    if not hasattr(module, attr):
        raise AttributeError(f'--agent {path}: module {module_name!r} has no attribute {attr!r}')
    target: object = getattr(module, attr)
    if isinstance(target, type):
        raise TypeError(f'--agent {path}: {attr!r} is a class; point at an Agent instance instead')
    if not isinstance(target, AbstractAgent):
        raise TypeError(f'--agent {path}: expected a Pydantic AI Agent instance, got {type(target).__name__}')
    # Generic parameters are erased at runtime; `chat` passes `deps=None` and only displays the output.
    return target  # pyright: ignore[reportUnknownVariableType]


def _from_spec_file(path: str) -> AbstractAgent[None, object]:
    """The agent the spec file at `path` describes, naming the file in any error."""
    if not Path(path).is_file():
        raise FileNotFoundError(f'--agent {path}: no such agent spec file')
    try:
        return Agent.from_file(path, defer_model_check=True)
    except (UserError, ValidationError, ValueError, yaml.YAMLError) as exc:
        raise ValueError(f'--agent {path}: not a valid agent spec: {exc}') from exc


def _without_deps(path: str, agent: AbstractAgent[None, object]) -> AbstractAgent[None, object]:
    """Refuse an agent whose `deps_type` needs deps, since `--agent` runs with `deps=None`.

    A `deps_type` that admits `None`, such as `Deps | None`, runs with `deps=None`.
    """
    deps_type: object = agent.deps_type
    # Only a union's arguments say it admits `None`: `Callable[[str], None]` has `NoneType` among its own.
    optional = get_origin(deps_type) in (Union, UnionType) and NoneType in get_args(deps_type)
    if deps_type not in (NoneType, object, Any) and not optional:
        name = deps_type.__name__ if isinstance(deps_type, type) else str(deps_type)
        raise TypeError(
            f'--agent {path}: the agent needs deps of type {name}; '
            'pass deps from Python with chat(agent, deps=...) instead'
        )
    return agent
