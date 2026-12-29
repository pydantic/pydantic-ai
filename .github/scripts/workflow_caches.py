"""The workflow models and the cache check that the workflow cache tests share."""

from __future__ import annotations

import re
from collections.abc import Iterator
from pathlib import Path

import yaml
from pydantic import BaseModel, Field

GITHUB = Path(__file__).parents[1]

# Actions a job that must restore no cache may use, with the inputs that turn their caches off. Add an action only after
# reading whether it restores a cache.
CACHE_INPUTS: dict[str, dict[str, str]] = {
    'CodSpeedHQ/action': {'cache-instruments': 'false'},
    'LocalStack/setup-localstack': {},
    'actions/checkout': {},
    'actions/create-github-app-token': {},
    'actions/download-artifact': {},
    'actions/github-script': {},
    'actions/setup-node': {'cache': '', 'package-manager-cache': 'false'},
    'actions/setup-python': {'cache': ''},
    'actions/upload-artifact': {},
    'anthropics/claude-code-action': {},
    'astral-sh/setup-uv': {'enable-cache': 'false'},
    'github/gh-aw-actions/setup': {},
    'github/gh-aw-actions/setup-cli': {},
    'lycheeverse/lychee-action': {},
    'peter-evans/create-issue-from-file': {},
    'pypa/gh-action-pypi-publish': {},
    'slackapi/slack-github-action': {},
}

EXPRESSION = re.compile(
    r"\$\{\{ (?P<name>[\w.-]+)(?: == '(?P<equal>[^']*)' && '(?P<then>[^']*)' \|\| '(?P<otherwise>[^']*)')? \}\}"
)


class Step(BaseModel):
    id: str = ''
    uses: str = ''
    run: str = ''
    options: dict[str, str] = Field(default_factory=dict[str, str], alias='with')

    @property
    def action(self) -> str:
        return self.uses.partition('@')[0]


class Job(BaseModel):
    uses: str = ''
    options: dict[str, str] = Field(default_factory=dict[str, str], alias='with')
    cache_mode: str | None = Field(default=None, alias='cache-mode')
    permissions: dict[str, str] | str | None = None
    needs: list[str] | str = []
    outputs: dict[str, str] = {}
    steps: list[Step] = []


class Input(BaseModel):
    default: str = ''


class Output(BaseModel):
    value: str


class Call(BaseModel):
    inputs: dict[str, Input] = {}
    outputs: dict[str, Output] = {}


class Triggers(BaseModel):
    workflow_call: Call | str = ''


class Workflow(BaseModel):
    on: Triggers | list[str] | str
    cache_mode: str | None = Field(default=None, alias='cache-mode')
    permissions: dict[str, str] | str | None = None
    jobs: dict[str, Job]


class CompositeRuns(BaseModel):
    steps: list[Step]


class CompositeAction(BaseModel):
    inputs: dict[str, Input] = {}
    runs: CompositeRuns


def load(path: Path) -> object:
    return yaml.load(path.read_text(encoding='utf-8'), Loader=yaml.BaseLoader)


def resolve(value: str, context: dict[str, str]) -> str:
    """Evaluate the expression forms the release path sets its cache inputs with. Any other expression stays as written."""
    match = EXPRESSION.fullmatch(value)
    if match is None or match['name'] not in context:
        return value
    actual = context[match['name']]
    if match['equal'] is None:
        return actual
    return (match['then'] if actual == match['equal'] else '') or match['otherwise']


def called_context(inputs: dict[str, Input], options: dict[str, str], context: dict[str, str]) -> dict[str, str]:
    """The context of a reusable workflow or local action called with `options`."""
    values = {name: declared.default for name, declared in inputs.items()} | options
    return {'github.ref_type': context['github.ref_type']} | {
        f'inputs.{name}': resolve(value, context) for name, value in values.items()
    }


def possible_caches(steps: list[Step], context: dict[str, str] | None = None) -> Iterator[str]:
    """What keeps `steps` from being known to restore no cache.

    Without `context`, every expression stays as written.
    """
    for step in steps:
        if step.action.startswith(('./', '$/')):
            # gh-aw's detection job checks this repository out into `.gh-aw-detector`.
            path = step.action.removeprefix('$/').removeprefix('./').removeprefix('.gh-aw-detector/')
            action = CompositeAction.model_validate(load(GITHUB.parent / path / 'action.yml'))
            called = None if context is None else called_context(action.inputs, step.options, context)
            yield from possible_caches(action.runs.steps, called)
        elif step.action and step.action not in CACHE_INPUTS:
            yield f'{step.action} is not in CACHE_INPUTS'
        else:
            for name, off in CACHE_INPUTS.get(step.action, {}).items():
                value = step.options.get(name, '')
                if context is not None:
                    value = resolve(value, context)
                if value != off:
                    yield f'{step.action} needs `{name}` {off!r}, not {value!r}'
