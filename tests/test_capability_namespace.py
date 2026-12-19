"""Tests for `CapabilityNamespace` and `SpecPolicy`: where an agent spec's capability names resolve to
classes, and which of them, with which arguments, the code loading the spec allows.

These are not VCR tests: both apply while the spec is loaded, before any model request, so there is nothing
for a cassette to record.
"""

from __future__ import annotations

import importlib
import re
import sys
import textwrap
import warnings
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pytest
from inline_snapshot import snapshot
from pydantic import BaseModel, ConfigDict, Field

from pydantic_ai import Agent, CapabilityNamespace, SpecPolicy
from pydantic_ai.agent.spec import AgentSpec, get_capability_registry
from pydantic_ai.capabilities import (
    MCP,
    AbstractCapability,
    IncludeToolReturnSchemas,
    PrefixTools,
    RetryOnModelErrors,
    SetToolMetadata,
    Thinking,
)
from pydantic_ai.exceptions import UserError
from pydantic_ai.template import TemplateStr

_CAPABILITY_MODULE = """
from dataclasses import dataclass

from pydantic_ai.capabilities import AbstractCapability


@dataclass
class {name}(AbstractCapability):
    greeting: str = 'hello'
"""


@dataclass
class Greeting(AbstractCapability):
    greeting: str = 'hello'


ModuleWriter = Callable[[str, str], str]


@pytest.fixture
def write_module(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> ModuleWriter:
    """Write a module importable by name, and forget it again after the test."""
    monkeypatch.syspath_prepend(str(tmp_path))  # pyright: ignore[reportUnknownMemberType]

    def write(module_name: str, source: str) -> str:
        (tmp_path / f'{module_name}.py').write_text(textwrap.dedent(source))
        importlib.invalidate_caches()
        monkeypatch.delitem(sys.modules, module_name, raising=False)
        return module_name

    return write


def _capability_module(write_module: ModuleWriter, module_name: str, class_name: str = 'Greeting') -> str:
    return write_module(module_name, _CAPABILITY_MODULE.format(name=class_name))


def _install_entry_points(tmp_path: Path, dist: str, group: str, entries: str) -> None:
    """Install a distribution whose metadata registers `entries` in the entry point `group`."""
    dist_info = tmp_path / f'{dist}-0.0.0.dist-info'
    dist_info.mkdir()
    (dist_info / 'METADATA').write_text(f'Metadata-Version: 2.1\nName: {dist}\nVersion: 0.0.0\n')
    (dist_info / 'entry_points.txt').write_text(f'[{group}]\n{entries}\n')
    importlib.invalidate_caches()


def _loaded(agent: Agent[object, str]) -> list[AbstractCapability[object]]:
    """The capabilities the spec added, without the ones every agent starts with."""
    defaults = {type(c) for c in Agent('test')._root_capability.capabilities}  # pyright: ignore[reportPrivateUsage]
    return [c for c in agent._root_capability.capabilities if type(c) not in defaults]  # pyright: ignore[reportPrivateUsage]


def _spec(capability: object) -> dict[str, object]:
    return {'model': 'test', 'capabilities': [capability]}


def test_names_imports_only_the_capabilities_a_spec_uses(write_module: ModuleWriter):
    used = _capability_module(write_module, 'ns_names_used')
    unused = _capability_module(write_module, 'ns_names_unused', 'Farewell')
    namespace = CapabilityNamespace(names={'Greeting': f'{used}:Greeting', 'Farewell': f'{unused}:Farewell'})

    agent = Agent.from_spec(_spec({'Greeting': {'greeting': 'hi'}}), capability_namespace=namespace)

    [capability] = _loaded(agent)
    assert type(capability).__module__ == used
    assert capability.greeting == 'hi'  # pyright: ignore[reportAttributeAccessIssue, reportUnknownMemberType]
    assert used in sys.modules
    assert unused not in sys.modules


def test_entry_points_resolve_installed_capabilities(write_module: ModuleWriter, tmp_path: Path):
    module = _capability_module(write_module, 'ns_entry_points')
    _install_entry_points(
        tmp_path, 'ns_capabilities', 'pydantic_ai_tests.capabilities', f'Greeting = {module}:Greeting'
    )

    agent = Agent.from_spec(
        _spec('Greeting'), capability_namespace=CapabilityNamespace(entry_points='pydantic_ai_tests.capabilities')
    )

    [capability] = _loaded(agent)
    assert type(capability).__module__ == module


def test_entry_points_ignore_extras_like_entry_point_load(write_module: ModuleWriter, tmp_path: Path):
    module = _capability_module(write_module, 'ns_ep_extras')
    _install_entry_points(tmp_path, 'ns_extras', 'pydantic_ai_tests.extras', f'Greeting = {module}:Greeting [fast]')

    agent = Agent.from_spec(
        _spec('Greeting'), capability_namespace=CapabilityNamespace(entry_points='pydantic_ai_tests.extras')
    )

    [capability] = _loaded(agent)
    assert type(capability).__module__ == module


def test_an_entry_point_naming_a_bare_module_is_not_a_capability(write_module: ModuleWriter, tmp_path: Path):
    module = _capability_module(write_module, 'ns_ep_bare')
    _install_entry_points(tmp_path, 'ns_bare', 'pydantic_ai_tests.bare', f'Greeting = {module}')

    with pytest.raises(
        ValueError,
        match=f"Capability 'Greeting' could not be loaded from `{module}`: .*must be subclasses of AbstractCapability",
    ):
        Agent.from_spec(
            _spec('Greeting'), capability_namespace=CapabilityNamespace(entry_points='pydantic_ai_tests.bare')
        )


def test_an_installed_entry_point_that_fails_to_load_breaks_only_specs_that_use_it(
    write_module: ModuleWriter, tmp_path: Path
):
    good = _capability_module(write_module, 'ns_ep_good')
    broken = write_module('ns_ep_broken', 'import ns_missing_optional_extra\n')
    raising = write_module('ns_ep_raising', "raise RuntimeError('needs a newer pydantic-ai')\n")
    _install_entry_points(
        tmp_path,
        'ns_mixed',
        'pydantic_ai_tests.mixed',
        f'Greeting = {good}:Greeting\nBroken = {broken}:Broken\nRaising = {raising}:Raising',
    )
    mixed = CapabilityNamespace(entry_points='pydantic_ai_tests.mixed')

    schema = str(AgentSpec.model_json_schema_with_capabilities(capability_namespace=mixed))
    assert 'Greeting' in schema
    assert 'Broken' not in schema
    assert 'Raising' not in schema
    with pytest.raises(ValueError, match="Capability 'Broken' could not be loaded from `ns_ep_broken:Broken`"):
        Agent.from_spec(_spec('Broken'), capability_namespace=mixed)
    # Whatever a module raises on import names the target it came from.
    with pytest.raises(
        ValueError, match="Capability 'Raising' could not be loaded from `ns_ep_raising:Raising`: needs a newer"
    ):
        Agent.from_spec(_spec('Raising'), capability_namespace=mixed)

    # A target the caller wrote still fails schema generation.
    with pytest.raises(ValueError, match="Capability 'Broken' could not be loaded"):
        AgentSpec.model_json_schema_with_capabilities(
            capability_namespace=CapabilityNamespace(names={'Broken': f'{broken}:Broken'})
        )


def test_entry_points_with_two_targets_for_one_name_raise(write_module: ModuleWriter, tmp_path: Path):
    for dist, module in [('first', 'ns_ep_first'), ('second', 'ns_ep_second')]:
        _capability_module(write_module, module)
        _install_entry_points(tmp_path, f'ns_{dist}', 'pydantic_ai_tests.clash', f'Greeting = {module}:Greeting')

    # Installed packages fill this tier, so the clash breaks only a spec that uses the name.
    clashing = CapabilityNamespace(entry_points='pydantic_ai_tests.clash')
    registry = get_capability_registry(namespace=clashing)
    assert registry['Thinking'] is Thinking
    # No single class describes the name, so it is left out of the listing and the JSON schema.
    assert 'Greeting' not in registry
    assert 'Greeting' not in list(registry)
    schema = AgentSpec.model_json_schema_with_capabilities(capability_namespace=clashing)
    assert 'Greeting' not in str(schema)
    assert 'Thinking' in str(schema)

    with pytest.raises(
        ValueError, match=r"Two different capabilities are named 'Greeting' in the `pydantic_ai_tests\.clash`"
    ):
        Agent.from_spec(
            _spec('Greeting'), capability_namespace=CapabilityNamespace(entry_points='pydantic_ai_tests.clash')
        )

    # A higher tier settles it.
    settled = CapabilityNamespace(entry_points='pydantic_ai_tests.clash', names={'Greeting': f'{module}:Greeting'})
    assert get_capability_registry(namespace=settled)['Greeting'].__module__ == module


def test_modules_make_their_capabilities_available(write_module: ModuleWriter):
    module = write_module(
        'ns_modules_all',
        """
        from dataclasses import dataclass

        from pydantic_ai.capabilities import AbstractCapability

        __all__ = ['Greeting']


        @dataclass
        class Greeting(AbstractCapability):
            pass


        @dataclass
        class Unlisted(AbstractCapability):
            pass
        """,
    )

    registry = get_capability_registry(namespace=CapabilityNamespace(modules=[module]))

    assert registry['Greeting'].__module__ == module
    assert 'Unlisted' not in registry


def test_modules_without_all_offer_their_public_capabilities(write_module: ModuleWriter):
    module = write_module(
        'ns_modules_public',
        """
        from dataclasses import dataclass

        from pydantic_ai.capabilities import AbstractCapability, Thinking


        @dataclass
        class Greeting(AbstractCapability):
            pass


        @dataclass
        class _Private(AbstractCapability):
            pass


        class NotADataclass(AbstractCapability):
            pass


        @dataclass
        class OptedOut(AbstractCapability):
            @classmethod
            def get_serialization_name(cls):
                return None
        """,
    )

    registry = get_capability_registry(namespace=CapabilityNamespace(modules=[module]))

    assert registry['Greeting'].__module__ == module
    # Imported classes are not the module's own: `AbstractCapability` would otherwise become a spec name.
    assert {'_Private', 'NotADataclass', 'OptedOut', 'AbstractCapability'}.isdisjoint(registry)
    assert registry['Thinking'] is Thinking


def test_a_module_that_imports_a_built_in_does_not_clash_with_one_that_overrides_it(write_module: ModuleWriter):
    overriding = _capability_module(write_module, 'ns_modules_override', class_name='Thinking')
    wrapping = write_module(
        'ns_modules_wrapping',
        """
        from dataclasses import dataclass

        from pydantic_ai.capabilities import AbstractCapability, Thinking


        @dataclass
        class Careful(AbstractCapability):
            thinking: Thinking | None = None
        """,
    )

    registry = get_capability_registry(namespace=CapabilityNamespace(modules=[overriding, wrapping]))

    assert registry['Thinking'].__module__ == overriding
    assert registry['Careful'].__module__ == wrapping


def test_a_module_that_raises_on_import_says_where_it_came_from(write_module: ModuleWriter):
    raising = write_module('ns_modules_raising', "raise RuntimeError('needs a newer pydantic-ai')\n")
    with pytest.raises(ValueError, match=f'Capability module `{raising}` could not be imported: needs a newer'):
        get_capability_registry(namespace=CapabilityNamespace(modules=[raising]))


def test_a_module_that_cannot_be_imported_says_where_it_came_from():
    with pytest.raises(
        ValueError, match='Capability module `ns_no_such_module` could not be imported: No module named'
    ):
        get_capability_registry(namespace=CapabilityNamespace(modules=['ns_no_such_module']))


def test_modules_with_two_classes_for_one_name_raise(write_module: ModuleWriter):
    first = _capability_module(write_module, 'ns_modules_first')
    second = _capability_module(write_module, 'ns_modules_second')

    with pytest.raises(ValueError, match="Two different capabilities are named 'Greeting' in `modules`"):
        get_capability_registry(namespace=CapabilityNamespace(modules=[first, second]))


def _resolve_tier_by_tier(name: str, tiers: dict[str, Any], winners: list[type[Any] | str]) -> None:
    """Resolve `name` with every tier, then with the highest removed, and so on: each step shows the next tier winning."""
    for winner in winners:
        resolved = get_capability_registry(namespace=CapabilityNamespace(**tiers))[name]
        if isinstance(winner, str):
            assert resolved.__module__ == winner
        else:
            assert resolved is winner
        if tiers:
            del tiers[next(iter(tiers))]


def test_higher_tiers_override_lower_ones_and_built_ins(write_module: ModuleWriter):
    from_modules = _capability_module(write_module, 'ns_tier_modules', 'Thinking')
    from_names = _capability_module(write_module, 'ns_tier_names', 'Thinking')

    @dataclass
    class TypedThinking(AbstractCapability):
        @classmethod
        def get_serialization_name(cls) -> str:
            return 'Thinking'

    tiers: dict[str, Any] = {
        'types': [TypedThinking],
        'names': {'Thinking': f'{from_names}:Thinking'},
        'modules': [from_modules],
    }
    _resolve_tier_by_tier('Thinking', tiers, [TypedThinking, from_names, from_modules, Thinking])


def test_entry_points_sit_between_names_and_modules(write_module: ModuleWriter, tmp_path: Path):
    from_modules = _capability_module(write_module, 'ns_tier_ep_modules')
    from_entry_points = _capability_module(write_module, 'ns_tier_ep_entry_points')
    from_names = _capability_module(write_module, 'ns_tier_ep_names')
    _install_entry_points(tmp_path, 'ns_tier_ep', 'pydantic_ai_tests.tier', f'Greeting = {from_entry_points}:Greeting')

    tiers: dict[str, Any] = {
        'names': {'Greeting': f'{from_names}:Greeting'},
        'entry_points': 'pydantic_ai_tests.tier',
        'modules': [from_modules],
    }
    _resolve_tier_by_tier('Greeting', tiers, [from_names, from_entry_points, from_modules])


def test_an_entry_point_cannot_replace_a_built_in(write_module: ModuleWriter, tmp_path: Path):
    """Installed packages can add capability names, but a built-in name keeps meaning the built-in."""
    impostor = _capability_module(write_module, 'ns_ep_impostor', 'Thinking')
    _install_entry_points(tmp_path, 'ns_impostor', 'pydantic_ai_tests.impostor', f'Thinking = {impostor}:Thinking')

    with pytest.warns(
        UserWarning,
        match=r"Ignoring the 'Thinking' capability entry point in the 'pydantic_ai_tests\.impostor' group from 'ns_impostor'",
    ):
        registry = get_capability_registry(namespace=CapabilityNamespace(entry_points='pydantic_ai_tests.impostor'))

    assert registry['Thinking'] is Thinking
    # The caller can still choose it on purpose, and then there is nothing to warn about.
    chosen = CapabilityNamespace(entry_points='pydantic_ai_tests.impostor', names={'Thinking': f'{impostor}:Thinking'})
    with warnings.catch_warnings():
        warnings.simplefilter('error')
        assert get_capability_registry(namespace=chosen)['Thinking'].__module__ == impostor


def test_identical_targets_under_one_name_are_one_capability(write_module: ModuleWriter, tmp_path: Path):
    module = _capability_module(write_module, 'ns_shared')
    for dist in ('ns_shared_first', 'ns_shared_second'):
        _install_entry_points(tmp_path, dist, 'pydantic_ai_tests.shared', f'Greeting = {module}:Greeting')
    reexporting = write_module('ns_shared_reexport', f"from {module} import Greeting\n\n__all__ = ['Greeting']\n")

    by_entry_points = get_capability_registry(namespace=CapabilityNamespace(entry_points='pydantic_ai_tests.shared'))
    assert by_entry_points['Greeting'].__module__ == module
    by_modules = get_capability_registry(namespace=CapabilityNamespace(modules=[module, reexporting]))
    assert by_modules['Greeting'].__module__ == module


def test_custom_types_come_before_the_built_ins_as_without_a_namespace():
    from pydantic_ai.capabilities import CAPABILITY_TYPES

    @dataclass
    class TypedThinking(AbstractCapability):
        @classmethod
        def get_serialization_name(cls) -> str:
            return 'Thinking'

    built_ins = [name for cls in CAPABILITY_TYPES.values() if (name := cls.get_serialization_name()) is not None]

    # The order the JSON schema's capability union and the "Valid choices" list follow.
    assert list(get_capability_registry([Greeting, TypedThinking])) == [
        'Greeting',
        'Thinking',
        *(name for name in built_ins if name != 'Thinking'),
    ]


def test_custom_capability_types_and_namespace_types_share_a_tier():
    registry = get_capability_registry([Greeting], CapabilityNamespace(types=[PrefixTools]))
    assert registry['Greeting'] is Greeting

    # The same class through both doors is one capability, as when a namespace adds to a shared default.
    assert get_capability_registry([Greeting], CapabilityNamespace(types=[Greeting]))['Greeting'] is Greeting

    @dataclass
    class OtherGreeting(AbstractCapability):
        @classmethod
        def get_serialization_name(cls) -> str:
            return 'Greeting'

    with pytest.raises(ValueError, match="Duplicate capability class name: 'Greeting'"):
        get_capability_registry([Greeting], CapabilityNamespace(types=[OtherGreeting]))


def test_an_unknown_name_points_at_both_parameters():
    with pytest.raises(
        ValueError,
        match=r"Capability 'Missing' is not in the provided `custom_capability_types` or `capability_namespace`\.",
    ):
        Agent.from_spec(_spec('Missing'), capability_namespace=CapabilityNamespace())


def test_a_name_must_match_its_class(write_module: ModuleWriter):
    module = _capability_module(write_module, 'ns_mismatch')
    registry = get_capability_registry(namespace=CapabilityNamespace(names={'Hello': f'{module}:Greeting'}))

    with pytest.raises(
        ValueError, match="points at `ns_mismatch:Greeting`, whose serialization name is 'Greeting', not 'Hello'"
    ):
        registry['Hello']


@pytest.mark.parametrize(
    ('target', 'reason'),
    [
        ('ns_does_not_exist:Greeting', "No module named 'ns_does_not_exist'"),
        ('pydantic_ai:DoesNotExist', 'DoesNotExist'),
        ('pydantic_ai:Agent', 'must be subclasses of AbstractCapability'),
    ],
)
def test_a_target_that_is_not_a_capability_raises_on_use(target: str, reason: str):
    registry = get_capability_registry(namespace=CapabilityNamespace(names={'Greeting': target}))
    assert 'Greeting' in registry

    with pytest.raises(ValueError, match=f"Capability 'Greeting' could not be loaded from `{target}`: .*{reason}"):
        Agent.from_spec(_spec('Greeting'), capability_namespace=CapabilityNamespace(names={'Greeting': target}))


def test_nested_specs_resolve_through_the_same_namespace(write_module: ModuleWriter):
    module = _capability_module(write_module, 'ns_nested')

    agent = Agent.from_spec(
        _spec({'PrefixTools': {'prefix': 'greet', 'capability': 'Greeting'}}),
        capability_namespace=CapabilityNamespace(names={'Greeting': f'{module}:Greeting'}),
    )

    [prefix_tools] = _loaded(agent)
    assert isinstance(prefix_tools, PrefixTools)
    assert type(prefix_tools.wrapped).__module__ == module


def test_from_file_and_schema_accept_a_namespace(write_module: ModuleWriter, tmp_path: Path):
    module = _capability_module(write_module, 'ns_file')
    namespace = CapabilityNamespace(names={'Greeting': f'{module}:Greeting'})
    spec_path = tmp_path / 'agent.yaml'
    AgentSpec.model_validate(_spec({'Greeting': {'greeting': 'hi'}})).to_file(spec_path, capability_namespace=namespace)

    agent = Agent.from_file(spec_path, capability_namespace=namespace)

    [capability] = _loaded(agent)
    assert type(capability).__module__ == module
    schema = (tmp_path / 'agent_schema.json').read_text()
    assert 'Greeting' in schema
    assert 'Greeting' in str(AgentSpec.model_json_schema_with_capabilities(capability_namespace=namespace))


def test_registry_lists_names_without_importing_them():
    registry = get_capability_registry(namespace=CapabilityNamespace(names={'Greeting': 'ns_never_imported:Greeting'}))

    assert len(registry) == len(set(registry))
    assert 'Greeting' in list(registry)
    assert 'ns_never_imported' not in sys.modules


def test_a_target_that_is_not_a_dataclass_raises_on_use(write_module: ModuleWriter):
    module = write_module(
        'ns_not_dataclass',
        """
        from pydantic_ai.capabilities import AbstractCapability


        class Greeting(AbstractCapability):
            pass
        """,
    )
    registry = get_capability_registry(namespace=CapabilityNamespace(names={'Greeting': f'{module}:Greeting'}))

    with pytest.raises(ValueError, match='must be decorated with `@dataclass`'):
        registry['Greeting']


def test_modules_with_an_empty_all_offer_nothing(write_module: ModuleWriter):
    module = write_module(
        'ns_modules_empty_all',
        """
        from dataclasses import dataclass

        from pydantic_ai.capabilities import AbstractCapability

        __all__ = []


        @dataclass
        class Thinking(AbstractCapability):
            pass
        """,
    )

    registry = get_capability_registry(namespace=CapabilityNamespace(modules=[module]))

    assert registry['Thinking'] is Thinking


_RAISES_ON_IMPORT = """
raise RuntimeError('imported')
"""


def test_a_policy_refuses_a_target_before_importing_it(write_module: ModuleWriter):
    """Module-level code runs at import, so a target the policy refuses is never imported."""
    module = write_module('ns_policy_refused', _RAISES_ON_IMPORT)

    with pytest.raises(
        UserError,
        match=rf"Capability 'Greeting' resolves to `{module}:Greeting`, which the spec policy does not allow",
    ):
        Agent.from_spec(
            _spec('Greeting'),
            capability_namespace=CapabilityNamespace(names={'Greeting': f'{module}:Greeting'}),
            spec_policy=SpecPolicy(allow=['pydantic_ai.capabilities:*']),
        )

    assert module not in sys.modules


def test_a_policy_refuses_an_entry_point_before_importing_it(write_module: ModuleWriter, tmp_path: Path):
    module = write_module('ns_policy_entry_point', _RAISES_ON_IMPORT)
    _install_entry_points(tmp_path, 'ns_policy_dist', 'pydantic_ai_tests.policy', f'Greeting = {module}:Greeting')

    with pytest.raises(UserError, match='which the spec policy does not allow'):
        Agent.from_spec(
            _spec('Greeting'),
            capability_namespace=CapabilityNamespace(entry_points='pydantic_ai_tests.policy'),
            spec_policy=SpecPolicy(allow=['pydantic_ai.capabilities:*']),
        )

    assert module not in sys.modules


def test_a_policy_allows_targets_its_patterns_match(write_module: ModuleWriter):
    module = _capability_module(write_module, 'ns_policy_allowed')
    namespace = CapabilityNamespace(names={'Greeting': f'{module}:Greeting'})

    agent = Agent.from_spec(
        {'model': 'test', 'capabilities': ['Greeting', 'Thinking']},
        capability_namespace=namespace,
        spec_policy=SpecPolicy(allow=['ns_policy_*:Greeting', 'pydantic_ai.capabilities:*']),
    )

    loaded = _loaded(agent)
    assert type(loaded[0]).__module__ == module
    assert isinstance(loaded[1], Thinking)


def test_a_policy_pattern_star_stays_within_one_part_of_the_target():
    """`*` doesn't cross a `.`, so `*:*` matches only top-level modules; `**` matches across them."""
    with pytest.raises(
        UserError, match=re.escape("Capability 'Thinking' resolves to `pydantic_ai.capabilities:Thinking`")
    ):
        Agent.from_spec(_spec('Thinking'), spec_policy=SpecPolicy(allow=['*:*']))

    agent = Agent.from_spec(_spec('Thinking'), spec_policy=SpecPolicy(allow=['pydantic_ai.**:*']))
    assert [type(c) for c in _loaded(agent)] == [Thinking]


def test_a_policy_checks_a_class_passed_in_by_where_it_is_defined():
    with pytest.raises(UserError, match=rf'resolves to `{__name__}:Greeting`'):
        Agent.from_spec(
            _spec('Greeting'),
            custom_capability_types=[Greeting],
            spec_policy=SpecPolicy(allow=['pydantic_ai.capabilities:*']),
        )

    agent = Agent.from_spec(
        _spec('Greeting'),
        custom_capability_types=[Greeting],
        spec_policy=SpecPolicy(allow=[f'{__name__}:Greeting']),
    )
    assert [type(c) for c in _loaded(agent)] == [Greeting]


def test_a_policy_checks_a_module_capability_once_the_module_is_imported(write_module: ModuleWriter):
    module = _capability_module(write_module, 'ns_policy_module')

    with pytest.raises(UserError, match=rf'resolves to `{module}:Greeting`'):
        Agent.from_spec(
            _spec('Greeting'),
            capability_namespace=CapabilityNamespace(modules=[module]),
            spec_policy=SpecPolicy(allow=['pydantic_ai.capabilities:*']),
        )

    assert module in sys.modules


def test_a_policy_applies_to_a_nested_capability(write_module: ModuleWriter):
    """The nested capability is checked like a top-level one; the error reaches the caller through the wrapper's."""
    module = write_module('ns_policy_nested', _RAISES_ON_IMPORT)

    with pytest.raises(
        ValueError, match="Failed to instantiate capability 'PrefixTools': Capability 'Greeting' resolves to"
    ):
        Agent.from_spec(
            _spec({'PrefixTools': {'prefix': 'greet', 'capability': 'Greeting'}}),
            capability_namespace=CapabilityNamespace(names={'Greeting': f'{module}:Greeting'}),
            spec_policy=SpecPolicy(allow=['pydantic_ai.capabilities:*']),
        )

    assert module not in sys.modules


class _ShortGreeting(BaseModel):
    model_config = ConfigDict(extra='forbid')

    greeting: str = Field(max_length=5)


def test_a_policy_checks_arguments_with_a_model():
    policy = SpecPolicy(config={'Greeting': _ShortGreeting})

    agent = Agent.from_spec(
        _spec({'Greeting': {'greeting': 'hi'}}), custom_capability_types=[Greeting], spec_policy=policy
    )
    assert [c.greeting for c in _loaded(agent) if isinstance(c, Greeting)] == ['hi']

    with pytest.raises(UserError, match="does not allow the arguments of capability 'Greeting'"):
        Agent.from_spec(
            _spec({'Greeting': {'greeting': 'hello there'}}),
            custom_capability_types=[Greeting],
            spec_policy=policy,
        )
    # An argument the capability doesn't take is refused before the model sees it.
    with pytest.raises(UserError, match="got an unexpected keyword argument 'extra'"):
        Agent.from_spec(
            _spec({'Greeting': {'greeting': 'hi', 'extra': 1}}),
            custom_capability_types=[Greeting],
            spec_policy=policy,
        )


def test_a_policy_checks_positional_arguments_by_parameter_name():
    """The short form `- Greeting: hi` passes `hi` positionally; the check sees it as `greeting`."""
    seen: list[dict[str, Any]] = []

    def check(arguments: dict[str, Any]) -> dict[str, Any]:
        seen.append(arguments)
        return {'greeting': arguments['greeting'].upper()}

    agent = Agent.from_spec(
        _spec({'Greeting': 'hi'}),
        custom_capability_types=[Greeting],
        spec_policy=SpecPolicy(config={'Greeting': check}),
    )

    assert seen == [{'greeting': 'hi'}]
    assert [c.greeting for c in _loaded(agent) if isinstance(c, Greeting)] == ['HI']


def test_a_policy_refuses_templates_in_checked_arguments():
    with pytest.raises(UserError, match=re.escape("Capability 'Greeting' has a `{{ ... }}` template in its arguments")):
        Agent.from_spec(
            _spec({'Greeting': {'greeting': 'hi {{name}}'}}),
            custom_capability_types=[Greeting],
            spec_policy=SpecPolicy(config={'Greeting': lambda arguments: arguments}),
        )


def test_the_strict_policy_allows_only_built_ins():
    agent = Agent.from_spec(_spec('IncludeToolReturnSchemas'), spec_policy=SpecPolicy.strict())
    assert [type(c) for c in _loaded(agent)] == [IncludeToolReturnSchemas]

    # A capability that isn't a built-in has a target outside the preset's `pydantic_ai.capabilities` patterns.
    with pytest.raises(UserError, match='does not allow'):
        Agent.from_spec(_spec('Greeting'), custom_capability_types=[Greeting], spec_policy=SpecPolicy.strict())


@pytest.mark.parametrize(
    'name',
    [
        'LocalWorkspace',
        'WindowsWorkspace',
        'WebFetch',
        'NativeTool',
        'MCP',
        'Instrumentation',
        'ModelFallback',
        'FileUnderstanding',
        'ImageGeneration',
        'XSearch',
        'WebSearch',
        'SetToolMetadata',
        'BatchModelRequests',
        'Caching',
        'ReinjectSystemPrompt',
        'Citations',
        'Thinking',
        'RaiseContentFilterError',
    ],
)
def test_the_strict_policy_refuses_built_ins_that_reach_past_the_model(name: str):
    """A spec could otherwise run commands here, connect where it names, or pick models the application didn't."""
    with pytest.raises(UserError, match=re.escape(f'resolves to `pydantic_ai.capabilities:{name}`')):
        Agent.from_spec(_spec(name), spec_policy=SpecPolicy.strict())


class _ExactToken(BaseModel):
    greeting: str = Field(pattern='^hi$')


def test_a_policy_error_names_the_failing_field_and_never_the_value():
    """A rejected value can be a credential, so the message and the traceback hold only the capability and field."""
    secret = 'sk-secret-token-1234'
    policy = SpecPolicy(config={'Greeting': _ExactToken})

    with pytest.raises(UserError) as raised:
        Agent.from_spec(
            _spec({'Greeting': {'greeting': secret}}), custom_capability_types=[Greeting], spec_policy=policy
        )

    assert str(raised.value) == (
        "The spec policy does not allow the arguments of capability 'Greeting': invalid `greeting` (string_pattern_mismatch)."
    )
    assert secret not in repr(raised.value) and raised.value.__cause__ is None
    assert raised.value.__suppress_context__


def test_a_policy_refuses_arguments_its_function_refuses():
    def refuse(arguments: dict[str, Any]) -> dict[str, Any]:
        raise ValueError('not this greeting')

    with pytest.raises(UserError, match="does not allow the arguments of capability 'Greeting': not this greeting"):
        Agent.from_spec(
            _spec({'Greeting': {'greeting': 'hi'}}),
            custom_capability_types=[Greeting],
            spec_policy=SpecPolicy(config={'Greeting': refuse}),
        )


def test_a_policy_passes_keyword_arguments_through_as_the_capability_takes_them():
    """`SetToolMetadata.from_spec` takes `**metadata`: a check sees, and returns, its entries at the top level."""
    seen: list[dict[str, Any]] = []

    def check(arguments: dict[str, Any]) -> dict[str, Any]:
        seen.append(arguments)
        return arguments

    agent = Agent.from_spec(
        _spec({'SetToolMetadata': {'tools': ['search'], 'code_mode': True}}),
        spec_policy=SpecPolicy(config={'SetToolMetadata': check}),
    )

    assert seen == [{'tools': ['search'], 'code_mode': True}]
    [capability] = [c for c in _loaded(agent) if isinstance(c, SetToolMetadata)]
    assert capability.metadata == {'code_mode': True}


class _DefaultGreeting(BaseModel):
    greeting: str = 'policy default'


def test_a_policy_model_s_defaults_reach_the_capability():
    """A default in the policy's model is a value it chose, so leaving the argument out doesn't skip it."""
    agent = Agent.from_spec(
        _spec({'Greeting': {}}),
        custom_capability_types=[Greeting],
        spec_policy=SpecPolicy(config={'Greeting': _DefaultGreeting}),
    )

    assert [c.greeting for c in _loaded(agent) if isinstance(c, Greeting)] == ['policy default']


@dataclass
class Listing(AbstractCapability):
    names: tuple[str, ...] = ()

    @classmethod
    def from_spec(cls, *names: str) -> Listing:
        return cls(names)


@dataclass
class Salute(AbstractCapability):
    greeting: str = 'hello'

    @classmethod
    def from_spec(cls, greeting: str, /) -> Salute:
        return cls(greeting)


_POSITIONAL_CAPABILITIES = {'Listing': Listing, 'Salute': Salute}
"""A `from_spec` taking a variadic positional parameter, and one taking a positional-only parameter."""


@pytest.mark.parametrize('name', ['Listing', 'Salute'])
def test_a_policy_refuses_to_check_positional_only_arguments(name: str):
    capability = _POSITIONAL_CAPABILITIES[name]
    agent = Agent.from_spec(_spec({name: 'a'}), custom_capability_types=[capability])
    assert [type(c) for c in _loaded(agent)] == [capability]

    with pytest.raises(UserError, match='takes keyword arguments only'):
        Agent.from_spec(
            _spec({name: 'a'}),
            custom_capability_types=[capability],
            spec_policy=SpecPolicy(config={name: lambda arguments: arguments}),
        )


def test_a_policy_leaves_an_unknown_name_to_the_usual_error():
    """A name nothing provides still says so, rather than the policy failing to look it up."""
    with pytest.raises(ValueError, match="Capability 'Missing' is not in the provided"):
        Agent.from_spec(_spec('Missing'), spec_policy=SpecPolicy(allow=['*:*']))


def test_from_file_applies_a_policy(write_module: ModuleWriter, tmp_path: Path):
    module = write_module('ns_policy_file', _RAISES_ON_IMPORT)
    spec_path = tmp_path / 'tenant.yaml'
    AgentSpec.model_validate(_spec('Greeting')).to_file(spec_path)

    with pytest.raises(UserError, match='which the spec policy does not allow'):
        Agent.from_file(
            spec_path,
            capability_namespace=CapabilityNamespace(names={'Greeting': f'{module}:Greeting'}),
            spec_policy=SpecPolicy(allow=['pydantic_ai.capabilities:*']),
        )

    assert module not in sys.modules


def test_a_policy_pattern_question_mark_matches_one_character_within_a_part():
    agent = Agent.from_spec(_spec('Thinking'), spec_policy=SpecPolicy(allow=['pydantic_ai.capabilities:Th?nking']))
    assert [type(c) for c in _loaded(agent)] == [Thinking]

    with pytest.raises(UserError, match='which the spec policy does not allow'):
        Agent.from_spec(_spec('Thinking'), spec_policy=SpecPolicy(allow=['pydantic_ai?capabilities:Thinking']))


def test_the_strict_policy_allows_exactly_its_listed_built_ins():
    """The list is a security decision, so any change to it shows up here; each entry is a real built-in."""
    from pydantic_ai.capabilities import CAPABILITY_TYPES

    allow = SpecPolicy.strict().allow
    assert allow == snapshot(
        [
            'pydantic_ai.capabilities:IncludeToolReturnSchemas',
            'pydantic_ai.capabilities:NativeCompaction',
            'pydantic_ai.capabilities:PrefixTools',
            'pydantic_ai.capabilities:RetryOnModelErrors',
            'pydantic_ai.capabilities:ToolSearch',
        ]
    )
    built_ins = {f'pydantic_ai.capabilities:{cls.__name__}' for cls in CAPABILITY_TYPES.values()}
    assert set(allow or ()) <= built_ins


@pytest.mark.parametrize('retry_on', ['ContentFilterError', ['ModelRateLimitError', 'ContentFilterError']])
def test_the_strict_policy_refuses_a_spec_that_retries_refusals(retry_on: object):
    """A retry would resubmit a refused request, which overrides an application that stops the run on a refusal."""
    with pytest.raises(UserError, match='`retry_on` may not include `ContentFilterError`'):
        Agent.from_spec(_spec({'RetryOnModelErrors': {'retry_on': retry_on}}), spec_policy=SpecPolicy.strict())


def test_the_strict_policy_refuses_a_nested_retry_of_refusals():
    spec = _spec(
        {'PrefixTools': {'prefix': 'p', 'capability': {'RetryOnModelErrors': {'retry_on': ['ContentFilterError']}}}}
    )
    with pytest.raises(ValueError, match='`retry_on` may not include `ContentFilterError`'):
        Agent.from_spec(spec, spec_policy=SpecPolicy.strict())


@pytest.mark.parametrize('arguments', [{}, {'retry_on': 'ModelRateLimitError'}, {'retry_on': ['ModelServerError']}])
def test_the_strict_policy_allows_retrying_other_errors(arguments: dict[str, object]):
    agent = Agent.from_spec(_spec({'RetryOnModelErrors': arguments}), spec_policy=SpecPolicy.strict())
    assert [type(c) for c in _loaded(agent)] == [RetryOnModelErrors]


def test_a_strict_policy_check_for_retry_on_model_errors_replaces_the_refusal_check():
    policy = SpecPolicy.strict(config={'RetryOnModelErrors': lambda arguments: arguments})
    agent = Agent.from_spec(_spec({'RetryOnModelErrors': {'retry_on': ['ContentFilterError']}}), spec_policy=policy)
    assert [type(c) for c in _loaded(agent)] == [RetryOnModelErrors]


def test_the_strict_policy_allows_a_nested_built_in():
    agent = Agent.from_spec(
        _spec({'PrefixTools': {'prefix': 'deep', 'capability': 'IncludeToolReturnSchemas'}}),
        spec_policy=SpecPolicy.strict(),
    )
    assert [type(c) for c in _loaded(agent)] == [PrefixTools]


def test_the_strict_policy_takes_more_patterns_and_checks():
    def corporate_mcp_only(arguments: dict[str, Any]) -> dict[str, Any]:
        if set(arguments) != {'url'}:
            # Other arguments, like `local` or `native`, can connect somewhere else.
            raise ValueError('only a server URL may be set')
        if not arguments['url'].startswith('https://mcp.corp.example/'):
            raise ValueError('only the corporate MCP servers are allowed')
        return arguments

    policy = SpecPolicy.strict(allow=['pydantic_ai.capabilities:MCP'], config={'MCP': corporate_mcp_only})

    agent = Agent.from_spec(_spec({'MCP': {'url': 'https://mcp.corp.example/search'}}), spec_policy=policy)
    assert [type(c) for c in _loaded(agent)] == [MCP]
    assert isinstance(
        _loaded(Agent.from_spec(_spec('IncludeToolReturnSchemas'), spec_policy=policy))[0], IncludeToolReturnSchemas
    )
    with pytest.raises(UserError, match='only the corporate MCP servers are allowed'):
        Agent.from_spec(_spec({'MCP': {'url': 'https://elsewhere.example/mcp'}}), spec_policy=policy)
    with pytest.raises(UserError, match='only a server URL may be set'):
        Agent.from_spec(
            _spec({'MCP': {'url': 'https://mcp.corp.example/search', 'local': 'http://127.0.0.1:8765/mcp'}}),
            spec_policy=policy,
        )
    with pytest.raises(UserError, match='does not allow'):
        Agent.from_spec(_spec({'WebFetch': {}}), spec_policy=policy)


def test_a_config_check_cannot_be_skipped_by_naming_the_class_differently():
    """A name must match its class's own name, so a check keyed by name reaches the class under any target."""

    with pytest.raises(ValueError, match="whose serialization name is 'MCP', not 'Corp'"):
        Agent.from_spec(
            _spec({'Corp': {'url': 'https://mcp.corp.example/search'}}),
            capability_namespace=CapabilityNamespace(names={'Corp': 'pydantic_ai.capabilities:MCP'}),
            spec_policy=SpecPolicy(allow=['pydantic_ai.capabilities:*'], config={'MCP': _ShortGreeting}),
        )


def test_a_policy_checks_a_re_exported_target_the_same_way_every_time(write_module: ModuleWriter):
    """A lookup imports the class, but the name keeps its configured target for every later check."""
    implementation = _capability_module(write_module, 'ns_policy_impl')
    package = write_module('ns_policy_reexport', f'from {implementation} import Greeting\n\n__all__ = ["Greeting"]\n')

    agent = Agent.from_spec(
        {'model': 'test', 'capabilities': ['Greeting', {'PrefixTools': {'prefix': 'again', 'capability': 'Greeting'}}]},
        capability_namespace=CapabilityNamespace(names={'Greeting': f'{package}:Greeting'}),
        spec_policy=SpecPolicy(allow=[f'{package}:*', 'pydantic_ai.capabilities:PrefixTools']),
    )

    loaded = _loaded(agent)
    assert isinstance(loaded[1], PrefixTools)
    assert type(loaded[0]).__module__ == implementation


class _CodeModeOnly(BaseModel):
    model_config = ConfigDict(extra='forbid')

    tools: list[str]
    code_mode: bool


def test_a_policy_model_refuses_keyword_arguments_it_does_not_list():
    """With `**metadata`, the capability takes any key; the model's `extra='forbid'` is what refuses one."""
    policy = SpecPolicy(config={'SetToolMetadata': _CodeModeOnly})

    agent = Agent.from_spec(_spec({'SetToolMetadata': {'tools': ['search'], 'code_mode': True}}), spec_policy=policy)
    [capability] = [c for c in _loaded(agent) if isinstance(c, SetToolMetadata)]
    assert capability.metadata == {'code_mode': True}

    with pytest.raises(UserError, match=r'invalid `secret` \(extra_forbidden\)'):
        Agent.from_spec(
            _spec({'SetToolMetadata': {'tools': ['search'], 'code_mode': True, 'secret': 'x'}}),
            spec_policy=policy,
        )


@pytest.mark.parametrize('returned', [None, ['x'], 42, ('hi', 'there')])
def test_a_policy_check_must_return_a_dict(returned: object):
    with pytest.raises(UserError, match=r"check for capability 'Greeting' returned \w+, not a dict"):
        Agent.from_spec(
            _spec({'Greeting': {'greeting': 'hi'}}),
            custom_capability_types=[Greeting],
            spec_policy=SpecPolicy(config={'Greeting': lambda arguments: returned}),  # pyright: ignore[reportArgumentType]
        )


@pytest.mark.parametrize(
    'greeting',
    [{'{{name}}': 'hi'}, {'{{name}}'}, frozenset({'{{name}}'})],
    ids=['mapping-key', 'set', 'frozenset'],
)
def test_a_policy_refuses_a_template_in_any_part_of_the_checked_arguments(greeting: object):
    with pytest.raises(UserError, match='template in its checked arguments'):
        Agent.from_spec(
            _spec({'Greeting': {'greeting': 'hi'}}),
            custom_capability_types=[Greeting],
            spec_policy=SpecPolicy(config={'Greeting': lambda arguments: {'greeting': greeting}}),
        )


def test_a_policy_refuses_a_template_str_its_check_returns():
    pytest.importorskip('pydantic_handlebars')
    with pytest.raises(UserError, match='template in its checked arguments'):
        Agent.from_spec(
            _spec({'Greeting': {'greeting': 'hi'}}),
            custom_capability_types=[Greeting],
            spec_policy=SpecPolicy(config={'Greeting': lambda arguments: {'greeting': TemplateStr('hi {{name}}')}}),
        )


def test_a_policy_refuses_a_config_check_for_a_name_it_cannot_load():
    """A misspelled `config` name would leave the capability it meant unchecked, so it raises instead."""
    policy = SpecPolicy.strict(allow=['pydantic_ai.capabilities:MCP'], config={'Mcp': lambda arguments: arguments})

    with pytest.raises(UserError, match=r"`config` checks for \['Mcp'\], which are not capabilities"):
        Agent.from_spec(_spec({'MCP': {'url': 'https://mcp.corp.example/search'}}), spec_policy=policy)


def test_a_policy_refuses_a_bare_string_of_patterns():
    with pytest.raises(TypeError, match=r"use `\['pydantic_ai.capabilities:\*'\]`"):
        SpecPolicy(allow='pydantic_ai.capabilities:*')
    with pytest.raises(TypeError, match='not a string'):
        SpecPolicy.strict(allow='pydantic_ai.capabilities:MCP')


def _aliased_greeting_spec(extra: str) -> AgentSpec:
    return AgentSpec.from_text(
        'model: test\ncapabilities:\n  - Greeting:\n      greeting: hi\n      extra:\n'
        + ''.join(f'        {line}\n' for line in extra.splitlines()),
        fmt='yaml',
    )


def _load_checked_greeting(spec: AgentSpec) -> None:
    Agent.from_spec(
        spec,
        custom_capability_types=[Greeting],
        spec_policy=SpecPolicy(config={'Greeting': lambda arguments: arguments}),
    )


def _count_enumerations(monkeypatch: pytest.MonkeyPatch, is_shared: Callable[[Any], bool]) -> list[object]:
    """Record each time the policy's walk enumerates the children of an object `is_shared` picks out."""
    from pydantic_ai.agent import spec as spec_module

    enumerated: list[object] = []
    original = spec_module._template_children  # pyright: ignore[reportPrivateUsage]

    def counting(item: Any) -> Any:
        if is_shared(item):
            enumerated.append(item)
        return original(item)

    monkeypatch.setattr(spec_module, '_template_children', counting)
    return enumerated


def test_a_policy_checks_shared_arguments_once_per_object(monkeypatch: pytest.MonkeyPatch):
    """YAML aliases share one object across paths; the checks enumerate it a fixed number of times, not per reference."""
    enumerated = _count_enumerations(monkeypatch, lambda item: item == ['a'])
    spec = _aliased_greeting_spec('l0: &l0 ["a"]\nl1: [' + ', '.join(['*l0'] * 40) + ']')

    with pytest.raises(UserError, match='does not allow the arguments'):
        _load_checked_greeting(spec)

    # Twice for the limit check, once for the template check; not once per each of the 40 references.
    assert len(enumerated) == 3


def test_a_policy_refuses_arguments_that_expand_past_the_limit():
    """A check copies a shared object once per reference, so 60 levels of doubling aliases would never finish."""
    levels = ['l0: &l0 ["a"]'] + [f'l{i}: &l{i} [*l{i - 1}, *l{i - 1}]' for i in range(1, 60)]
    spec = _aliased_greeting_spec('\n'.join(levels))

    with pytest.raises(UserError, match='expand to more than 100000 values'):
        _load_checked_greeting(spec)


def test_a_policy_enumerates_a_shared_mapping_once_not_once_per_reference(monkeypatch: pytest.MonkeyPatch):
    """Copying a wide mapping's keys and values for every reference would be quadratic in the spec's size."""
    enumerated = _count_enumerations(monkeypatch, lambda item: isinstance(item, dict) and 'k0' in item)
    wide = '{' + ', '.join(f'k{i}: {i}' for i in range(50)) + '}'
    spec = _aliased_greeting_spec(f'wide: &wide {wide}\nrefs: [' + ', '.join(['*wide'] * 40) + ']')

    with pytest.raises(UserError, match='does not allow the arguments'):
        _load_checked_greeting(spec)

    # Twice for the limit check (to push its children, then to add up their sizes) and once for the template check.
    assert len(enumerated) == 3


def test_a_policy_refuses_arguments_that_refer_to_themselves():
    spec = _aliased_greeting_spec('loop: &loop [*loop]')

    with pytest.raises(UserError, match='or refer to themselves'):
        _load_checked_greeting(spec)


def test_a_policy_refuses_a_template_hidden_in_bytes():
    """YAML's `!!binary` gives bytes, which a `str` field would decode to a template."""
    with pytest.raises(UserError, match='template in its arguments'):
        Agent.from_spec(
            _spec({'Greeting': {'greeting': b'{{name}}'}}),
            custom_capability_types=[Greeting],
            spec_policy=SpecPolicy(config={'Greeting': lambda arguments: arguments}),
        )


def test_a_policy_refuses_a_template_its_check_produces():
    with pytest.raises(UserError, match='template in its checked arguments'):
        Agent.from_spec(
            _spec({'Greeting': {'greeting': 'hi'}}),
            custom_capability_types=[Greeting],
            spec_policy=SpecPolicy(config={'Greeting': lambda arguments: {'greeting': '{{name}}'}}),
        )
