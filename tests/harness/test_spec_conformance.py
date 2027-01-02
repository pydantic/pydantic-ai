"""Every Harness capability's agent spec schema publishes its parameters, and every form it publishes loads.

See `tests/spec_conformance.py` for what each check does, and `tests/test_spec_conformance.py` for the core
capabilities. Every capability class in `pydantic_ai_harness` that a spec can name is checked, with the schema
`AgentSpec.model_json_schema_with_capabilities()` generates when it is a custom capability type.

A parameter a class keeps out of its spec on purpose goes in `OPT_OUT` with the reason, and one a defect keeps out
goes in `KNOWN`, linked to the issue tracking it. `KNOWN_UNLOADABLE` holds a parameter whose published schema accepts
values its type rejects, `KNOWN_REJECTED` a class whose `from_spec` rejects some form its schema publishes, and
`KNOWN_SCHEMA_FAILURES` a class whose schema can't be generated. Each expects the failure, so an entry has to go once
its class is fixed.

`NARROWED_FROM_SPEC` lists the classes whose `from_spec` restates `__init__` with narrower types, so a subclass
doesn't inherit it: see `pydantic_ai_harness._from_spec`.
"""

from __future__ import annotations

import inspect
from dataclasses import MISSING, dataclass, fields
from functools import cache
from pathlib import Path

import pytest
from pydantic import PydanticInvalidForJsonSchema
from pydantic_core import SchemaError

from pydantic_ai.agent.spec import AgentSpec
from pydantic_ai.capabilities import AbstractCapability
from pydantic_ai_harness.ask_user import AskUser

from ..capability_cases import shipped_capability_types
from ..spec_conformance import (
    JsonSchema,
    check_capability_forms_load,
    check_capability_parameters,
)
from .capability_cases import CASES, HARNESS_CAPABILITY_PACKAGES

# Walking `pydantic_ai_harness` imports every optional capability module once; pinning this module to one xdist group
# and loading in a module fixture keeps collection fast on every worker and charges the walk once outside call budgets.
pytestmark = pytest.mark.xdist_group(name='harness-spec-conformance')


@cache
def _shipped_and_skipped() -> tuple[dict[str, type[AbstractCapability[None]]], list[str]]:
    """Walk and import harness modules lazily, inside tests rather than at pytest collection time."""
    return shipped_capability_types(HARNESS_CAPABILITY_PACKAGES)


@pytest.fixture(scope='module', autouse=True)
def _load_shipped_capabilities() -> None:
    """Pay for walking harness modules once per worker in setup, outside any test's call budget."""
    _shipped_and_skipped()


@cache
def _classes() -> dict[str, type[AbstractCapability[None]]]:
    """The classes a spec can name: concrete, decorated with `@dataclass` as the registry requires, and serializable."""
    shipped, _ = _shipped_and_skipped()
    return {
        name: cls
        for name, cls in shipped.items()
        if not inspect.isabstract(cls)
        and '__dataclass_fields__' in vars(cls)
        and cls.get_serialization_name() is not None
    }


_RUNTIME_ONLY = 'An SDK object, which a spec has no form for.'
_NO_DEFERRED_WORKSPACE = 'A workspace capability rejects `defer_loading=True`: its workspace is selected first.'
OPT_OUT: dict[str, dict[str, str]] = {
    'Agent37Sandbox': {'api_key': 'A credential, which `from_spec` reads from the environment instead.'},
    'AzureContainerAppsSandbox': {'client': _RUNTIME_ONLY},
    'BedrockAgentCoreSandbox': {'session': _RUNTIME_ONLY},
    'BoxdSandbox': {'client': _RUNTIME_ONLY},
    'BrowserUse': dict.fromkeys(
        ('llm', 'browser_profile', 'output_schema'),
        "Kept out of specs by `from_spec`: a spec-loaded instance uses the host run's model, the default browser and "
        'prose output.',
    ),
    'DaytonaSandbox': {'client': _RUNTIME_ONLY},
    'E2BSandbox': {'client': _RUNTIME_ONLY},
    'KubernetesSandbox': {'defer_loading': _NO_DEFERRED_WORKSPACE},
    'ManagedPrompt': {'logfire_instance': 'A `Logfire` instance, which a spec has no form for.'},
    'ModalSandbox': {
        'client': _RUNTIME_ONLY,
        'defer_loading': _NO_DEFERRED_WORKSPACE,
    },
    'OpenSandbox': {'connection': _RUNTIME_ONLY, 'defer_loading': _NO_DEFERRED_WORKSPACE},
    'Permissions': {'remembered': 'The approvals remembered during runs, not configuration.'},
    'PlaywrightBrowser': {'storage_state': 'Session credentials, which `from_spec` keeps out of specs.'},
    'StackOne': {'auth': 'A credential, which `from_spec` keeps out of specs.'},
}

_DISAGREEMENT = 'https://github.com/pydantic/pydantic-ai/issues/13979'
KNOWN: dict[str, dict[str, str]] = {
    'CDPBrowser': {'policy': _DISAGREEMENT},
    'CodeMode': {'os_policy': _DISAGREEMENT},
    'E2BSandbox': {'network_options': _DISAGREEMENT},
    'Memory': {'write_metadata': _DISAGREEMENT},
    'OpenSandbox': {'network_policy': _DISAGREEMENT},
    'Planning': {'descriptions': _DISAGREEMENT},
    'PlaywrightBrowser': {'policy': _DISAGREEMENT},
}

KNOWN_UNLOADABLE: dict[str, dict[str, str]] = {'ReportToolErrors': {'exceptions': _DISAGREEMENT}}

KNOWN_REJECTED: dict[str, str] = {
    'ManagedPrompt': f'A prompt named by string needs `default`, which the schema publishes as optional: {_DISAGREEMENT}',
}

_SCHEMA_FAILURE = 'https://github.com/pydantic/pydantic-ai/issues/13978'
_HOSTED_MCP = 'The spec surface for `client` and `auth` is pending a decision.'
_SCHEMA_ERRORS: dict[str, tuple[type[Exception], str]] = {
    _SCHEMA_FAILURE: (PydanticInvalidForJsonSchema, 'Cannot generate a JsonSchema for core_schema.CallableSchema'),
    _HOSTED_MCP: (SchemaError, "'cls' must be valid as the first argument to 'isinstance'"),
}
KNOWN_SCHEMA_FAILURES: dict[str, str] = {
    'ToolOutputLimits': _SCHEMA_FAILURE,
    **dict.fromkeys(
        ('DayAI', 'GitHub', 'Grain', 'Linear', 'LogfireMCP', 'Notion', 'Ordinal', 'PostHog', 'Pylon', 'Slack'),
        _HOSTED_MCP,
    ),
}

NARROWED_FROM_SPEC = ('AskUser', 'IPythonCodeMode', 'PromptInjectionDefender')

CANDIDATES = sorted(CASES.keys() - KNOWN_SCHEMA_FAILURES.keys())


@cache
def _schema(cls: type[AbstractCapability[None]]) -> JsonSchema:
    return AgentSpec.model_json_schema_with_capabilities([cls])


# The schema still publishes deprecated parameters and a safety control's `defer_loading`, and loading either warns.
@pytest.mark.filterwarnings('ignore::pydantic_ai.PydanticAIDeprecationWarning')
@pytest.mark.filterwarnings('ignore:.*does nothing until the model loads it:UserWarning')
@pytest.mark.filterwarnings('ignore::pydantic_ai_harness.HarnessDeprecationWarning')
@pytest.mark.parametrize('name', CANDIDATES)
def test_spec_conformance(name: str, tmp_path: Path):
    """Schema generation runs once per capability for both parameter coverage and form loading."""
    cls = _classes().get(name)
    if cls is None:
        return
    schema = _schema(cls)
    check_capability_parameters(cls, schema, {**OPT_OUT.get(name, {}), **KNOWN.get(name, {})})
    check_capability_forms_load(
        cls, schema, tmp_path, [cls], KNOWN_UNLOADABLE.get(name, {}), known_rejected=name in KNOWN_REJECTED
    )


def _shipped_class(name: str) -> type[AbstractCapability[None]]:
    """The class a table names; when every module imported, a name with no class fails as a stale entry."""
    classes = _classes()
    _, skipped = _shipped_and_skipped()
    if name not in classes and skipped:  # pragma: lax no cover
        pytest.skip(f'{name} needs an optional dependency group that is not installed')
    return classes[name]


def test_known_schema_failures():
    classes = _classes()
    _, skipped = _shipped_and_skipped()
    for name in sorted(KNOWN_SCHEMA_FAILURES):
        if name not in classes and skipped:  # pragma: lax no cover
            continue
        error, match = _SCHEMA_ERRORS[KNOWN_SCHEMA_FAILURES[name]]
        with pytest.raises(error, match=match):
            AgentSpec.model_json_schema_with_capabilities([classes[name]])


def test_tables_name_checked_classes():
    # Only meaningful when every module imported: a class whose optional group isn't installed looks deleted. Every
    # module imports in the `test harness browser-use` CI job, which runs this file.
    classes = _classes()
    checked = classes.keys() - KNOWN_SCHEMA_FAILURES.keys()
    assert checked <= set(CANDIDATES), f'Classes missing from CASES: {sorted(checked - set(CANDIDATES))}'
    _, skipped = _shipped_and_skipped()
    tables = {**OPT_OUT, **KNOWN, **KNOWN_UNLOADABLE, **KNOWN_REJECTED}.keys() | {*NARROWED_FROM_SPEC}
    if not skipped:  # pragma: lax no cover
        assert tables <= checked, f'Remove the entries for classes that are gone: {sorted(tables - checked)}'
    else:  # pragma: lax no cover
        pytest.skip(f'Modules that did not import: {", ".join(sorted(skipped))}')


def test_narrowed_from_spec_keeps_init_parameters():
    """A narrowed `from_spec` takes the parameters `__init__` takes, of the same kinds and with the same defaults.

    Only the annotations may differ, so a spec-loaded instance can't drift from one built directly.
    """

    def parameters(signature: inspect.Signature) -> dict[str, tuple[object, object]]:
        return {p.name: (p.kind, p.default) for p in signature.parameters.values() if p.name != 'self'}

    for name in NARROWED_FROM_SPEC:
        cls = _shipped_class(name)
        assert parameters(inspect.signature(cls.from_spec)) == parameters(inspect.signature(cls.__init__)), name


def test_wider_from_spec_keeps_init_defaults():
    """A `from_spec` that takes more than `__init__` keeps the defaults of the parameters both take."""
    for name in ('Coder', 'StepPersistence'):
        cls = _shipped_class(name)
        spec = inspect.signature(cls.from_spec).parameters
        init = inspect.signature(cls.__init__).parameters
        shared = spec.keys() & init.keys() - {'self'}
        made = {
            f.name: f.default_factory() for f in fields(cls) if f.name in shared and f.default_factory is not MISSING
        }
        loaded = cls.from_spec()
        assert {p: getattr(loaded, p) if p in made else spec[p].default for p in shared} == {
            p: made.get(p, init[p].default) for p in shared
        }, name


def test_subclass_loads_its_own_fields_and_defaults():
    """A subclass loads through the default `from_spec`, which takes the fields it adds and keeps the defaults it sets."""
    for name in NARROWED_FROM_SPEC:
        parent = _shipped_class(name)

        @dataclass(kw_only=True)
        class Custom(parent):
            extra: str = 'default'
            description: str | None = 'custom'

        required = {
            p.name: None for p in inspect.signature(parent.from_spec).parameters.values() if p.default is p.empty
        }
        loaded = Custom.from_spec(**required, extra='set')
        assert isinstance(loaded, Custom)
        assert (loaded.extra, loaded.description) == ('set', 'custom')


def test_subclass_keeps_the_from_spec_it_defines():
    """A subclass that defines its own `from_spec`, and a subclass of that, load through it."""

    @dataclass(kw_only=True)
    class Custom(AskUser[None]):
        @classmethod
        def from_spec(cls, *args: object, **kwargs: object) -> AskUser[None]:
            return cls(answerer=None, description='own')

    class Grandchild(Custom):
        pass

    loaded = Grandchild.from_spec()
    assert isinstance(loaded, Grandchild)
    assert loaded.description == 'own'
