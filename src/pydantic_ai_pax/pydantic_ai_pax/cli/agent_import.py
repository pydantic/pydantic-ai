"""Resolve `--agent MODULE:ATTR`, or an agent spec file, to a Pydantic AI agent instance."""

import importlib
import sys
from importlib.util import find_spec
from pathlib import Path
from types import NoneType, UnionType
from typing import Any, Union, get_args, get_origin

import yaml
from pydantic import ValidationError

from pydantic_ai import Agent, AgentSpec
from pydantic_ai.agent import AbstractAgent, ModelSpec
from pydantic_ai.exceptions import UserError

SPEC_SUFFIXES = ('.yaml', '.yml', '.json')
"""File extensions `--agent` reads as an [agent spec](https://pydantic.dev/docs/ai/core-concepts/agent-spec/)."""


def is_spec_file(path: str) -> bool:
    """Whether `path` names a YAML or JSON agent spec file rather than `MODULE:ATTR`."""
    return Path(path).suffix.lower() in SPEC_SUFFIXES


def imported_from(path: str, folder: Path) -> bool:
    """Whether the `MODULE:ATTR` agent `path` was imported from a file under `folder`, not from an installed package.

    A `MODULE` that nothing installed provides is found in the directory Pax started in, so the same `--agent`
    imports a different module, or fails, from another directory.
    """
    module = sys.modules.get(path.partition(':')[0]) if not is_spec_file(path) else None
    if module is None or module.__file__ is None:
        return False
    file = Path(module.__file__).resolve()
    return file.is_relative_to(folder) and not file.is_relative_to(Path(sys.prefix).resolve())


def import_agent(path: str) -> tuple[AbstractAgent[None, object], str | None]:
    """Import `MODULE:ATTR`, or load an agent spec file, and return `(agent, spec_model)`.

    A path ending in `.yaml`, `.yml`, or `.json` is an agent spec, built with `AgentSpec.from_file` and
    `Agent.from_spec`; any model name it declares is moved off `agent` into `spec_model` so Pax's model
    resolver handles `-m`, `/keys`, and `/login` instead of `Agent.__aenter__` resolving it eagerly. For
    `MODULE:ATTR`, `spec_model` is `None`.

    The agent runs with `deps=None`, so one whose `deps_type` needs deps, or a spec whose `deps_schema`
    declares `required` properties, is refused here before any model request.

    The launch directory is appended to `sys.path`, after installed packages, only when nothing installed has the
    module's top-level name, so a module there resolves without installing it and an installed agent's later
    imports cannot resolve to it. A launch directory module whose top-level name is also installed resolves
    against the installed package instead, so it usually fails with "module not found".
    (`python -m pydantic_ai_pax` already puts it first, as for any script.)
    """
    agent, spec_model = _from_spec_file(path) if is_spec_file(path) else (_from_module(path), None)
    return _without_deps(path, agent), spec_model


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


def _from_spec_file(path: str) -> tuple[AbstractAgent[None, object], str | None]:
    """The agent the spec file at `path` describes, and its model name for Pax's resolver."""
    if not Path(path).is_file():
        raise FileNotFoundError(f'--agent {path}: no such agent spec file')
    try:
        spec = AgentSpec.from_file(path)
    except (UserError, ValidationError, ValueError, yaml.YAMLError) as exc:
        raise ValueError(f'--agent {path}: not a valid agent spec: {exc}') from exc
    required: object = spec.deps_schema.get('required') if spec.deps_schema else None
    if isinstance(required, list) and required:
        fields: list[object] = required  # pyright: ignore[reportUnknownVariableType]
        raise TypeError(
            f'--agent {path}: the agent needs deps ({", ".join(str(field) for field in fields)}); '
            'pass deps from Python with chat(agent, deps=...) instead'
        )
    if isinstance(spec.model, ModelSpec):
        # Pax's model resolver takes a model name, so a configured provider would be dropped without a word.
        raise TypeError(
            f'--agent {path}: a model with a configured provider is not supported yet; '
            "give the model by name, as 'provider:model', or pass the agent from Python with chat(agent)"
        )
    try:
        agent = Agent.from_spec(spec, defer_model_check=True)
    except (UserError, ValidationError, ValueError) as exc:
        raise ValueError(f'--agent {path}: not a valid agent spec: {exc}') from exc
    model = agent.model if isinstance(agent.model, str) else None
    agent.model = None
    return agent, model


def _without_deps(path: str, agent: AbstractAgent[None, object]) -> AbstractAgent[None, object]:
    """Refuse an agent whose `deps_type` needs deps, since `--agent` runs with `deps=None`.

    A `deps_type` that admits `None`, such as `Deps | None`, runs with `deps=None`.
    """
    deps_type: object = agent.deps_type
    # Only a union's arguments say it admits `None`: `Callable[[str], None]` has `NoneType` among its own.
    optional = get_origin(deps_type) in (Union, UnionType) and NoneType in get_args(deps_type)
    if deps_type not in (None, NoneType, object, Any) and not optional:
        name = deps_type.__name__ if isinstance(deps_type, type) else str(deps_type)
        raise TypeError(
            f'--agent {path}: the agent needs deps of type {name}; '
            'pass deps from Python with chat(agent, deps=...) instead'
        )
    return agent
