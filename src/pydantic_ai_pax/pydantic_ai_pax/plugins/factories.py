"""Turn a plugin declaration into a `Plugin`: import its module, then find and build what it names."""

import dataclasses
import hashlib
import importlib.util
import inspect
import re
import sys
from collections.abc import Sequence
from itertools import count
from pathlib import Path
from types import ModuleType
from typing import TYPE_CHECKING, Any

from pydantic import BaseModel

from pydantic_ai._utils import get_signature
from pydantic_ai.capabilities import AbstractCapability, AgentCapability
from pydantic_ai.exceptions import UserError
from pydantic_ai.messages import CAPABILITY_EVENT_TYPES, CAPABILITY_PART_TYPES, CUSTOM_EVENT_TYPES
from pydantic_ai_pax.config import PluginSettings
from pydantic_ai_pax.plugins import DepsT, NoSettings, Plugin, PluginHost, PluginScope

if TYPE_CHECKING:
    from pydantic_ai_pax.plugins.keys import KeySlot
    from pydantic_ai_pax.plugins.sign_in import SignInMethod

_FOLDER_PACKAGE = 'pax_plugins'
_imports = count()
_holders: dict[str, list[ModuleType]] = {}
"""The live imports of each single-file drop-in by its stable name, oldest first; the newest holds the name."""
_KIND_REGISTRIES: tuple[dict[str, type[Any]], ...] = (CAPABILITY_PART_TYPES, CUSTOM_EVENT_TYPES, CAPABILITY_EVENT_TYPES)
"""Core's registries of part and event kinds, whose redefinitions core canonicalizes when it serializes them."""
_DUPLICATE_KIND = re.compile(r"^Duplicate (capability part kind|custom event name|capability event kind) '([^']*)': ")
"""How core's `UserError` starts when a class claims a part or event kind another class registered, naming the kind."""
_REGISTRY_OF = {
    'capability part kind': CAPABILITY_PART_TYPES,
    'custom event name': CUSTOM_EVENT_TYPES,
    'capability event kind': CAPABILITY_EVENT_TYPES,
}
"""The registry each of core's duplicate-kind errors refers to."""


class ChangedKindError(ImportError):
    """A reloaded drop-in changes the fields of a part or event kind this process already registered."""


class RedefinedKindError(ImportError):
    """A drop-in loaded again defines a part or event kind in a module that keeps its per-import name."""


class CapabilitySettingsError(TypeError):
    """A `module:Capability` declaration's settings don't fit the capability's constructor."""


def import_file(name: str, path: Path, source: bytes | None = None) -> ModuleType:
    """Import a drop-in plugin file or package afresh, under a package of its folder private to this import.

    Another session or a reload importing it again gets its own package, leaving this module graph to the
    plugin built from it until `forget_file`. `source` is the file's bytes when the caller already read them,
    so the bytes it checked are the ones run.

    The file runs under a stable, counter-free `__name__`, so a class it defines keeps the same `__module__`
    across reloads and sessions. Core's kind registries (capability parts, events, typed message parts) treat a
    same-kind class as a redefinition, rather than a conflicting duplicate, only when `__module__` and
    `__qualname__` match, so a per-import name would make a reload or a second session loading the same drop-in
    raise a duplicate-kind `UserError` (#19094). `__spec__` and `__package__` keep the per-import private name,
    so relative imports and submodules stay isolated to this import (#17952, #18013).

    Known limitation: a drop-in *package* keeps the per-import name, for its `__init__.py` and its submodules alike.
    A package's `__name__` is how `from . import helper` finds a submodule (Python imports `<__name__>.helper`), so a
    stable one would import submodules outside this import's private package. Loading such a drop-in again, when it
    defines a part or event kind there or in a module it imports, raises `RedefinedKindError`, saying to restart Pax.
    """
    is_package = path.name == '__init__.py'
    root = path.parent.parent if is_package else path.parent
    folder = hashlib.sha256(str(root.resolve()).encode()).hexdigest()[:16]
    namespace = f'{_FOLDER_PACKAGE}_{folder}_{next(_imports)}'
    qualified = f'{namespace}.{name}'
    stable = qualified if is_package else f'{_FOLDER_PACKAGE}_{folder}.{name}'
    code = path.read_bytes() if source is None else source
    before = _registered_kinds(stable) if stable != qualified else {}
    package = ModuleType(namespace)
    package.__path__ = [str(root)]
    sys.modules[namespace] = package
    search = [str(path.parent)] if is_package else None
    spec = importlib.util.spec_from_file_location(qualified, path, submodule_search_locations=search)
    if spec is None or spec.loader is None:  # pragma: no cover -- importlib always builds a loader for a .py path.
        raise ImportError(f'Cannot load plugin from {path}')
    module = importlib.util.module_from_spec(spec)
    sys.modules[qualified] = module
    if stable != qualified:
        # `__spec__` and `__package__` stay private so relative imports resolve under this import's package; only the
        # name the code runs under, which a class reads off as its `__module__`, is made stable.
        module.__name__ = stable
        # The latest import of a drop-in takes the stable name, so anything resolving `sys.modules[cls.__module__]`
        # finds it, matching the kind registry, which also keeps the latest. It takes it before the file runs, as code
        # run at import resolves it too: `dataclasses` reads a postponed `ClassVar` annotation that way, and pydantic a
        # forward reference. `forget_file` hands the name back to the newest import still live.
        _holders.setdefault(stable, []).append(module)
        sys.modules[stable] = module
    try:
        exec(compile(code, str(path), 'exec'), module.__dict__)  # Explicitly trusted plugin source.
    except BaseException as exc:
        if stable != qualified:
            # A class the file defined before it raised took over its kind's registration: give it back.
            _restore_kinds(stable, before)
        forget_file(module)
        if _kind_of_an_earlier_import(exc, folder, namespace):
            raise RedefinedKindError(
                f'Restart Pax to load {name} again: it defines part or event kinds in a package or a module it '
                "imports, which can't be redefined in a running process."
            ) from exc
        raise
    if stable != qualified:
        _refuse_changed_kinds(stable, before, module)
    return module


def _kind_of_an_earlier_import(exc: BaseException, folder: str, namespace: str) -> bool:
    """Whether `exc` is core refusing a kind because an earlier import of a drop-in in this folder registered it.

    A package drop-in, and a module a single-file drop-in imports, keep their per-import names (see `import_file`),
    so core takes the class an import defines again as a distinct class claiming the same kind, not a redefinition,
    and says to pass another name, which would change the kind saved histories hold (#19737). Core raises a plain
    `UserError`, so its message is matched, for the kind it names: only when the class registered for that kind came
    from another import's private package of this folder is it this case, not a name two drop-ins both claim. Two
    different packages of one folder claiming a kind also match, which this can't tell apart from a reload. Until
    core matches a redefinition by its file (#19094), loading such a drop-in again needs a restart.
    """
    if not isinstance(exc, UserError) or (found := _DUPLICATE_KIND.match(str(exc))) is None:
        return False
    module: str = getattr(_REGISTRY_OF[found[1]].get(found[2]), '__module__', '')
    return module.startswith(f'{_FOLDER_PACKAGE}_{folder}_') and module.partition('.')[0] != namespace


def _registered_kinds(stable: str) -> dict[tuple[int, str], type[Any]]:
    """The part and event kinds a single-file drop-in's classes hold in core's registries, by registry and tag."""
    return {
        (index, tag): kind
        for index, registry in enumerate(_KIND_REGISTRIES)
        for tag, kind in registry.items()
        if kind.__module__ == stable
    }


def _field_names(kind: type[Any]) -> frozenset[str]:
    return frozenset(field.name for field in dataclasses.fields(kind))


def _refuse_changed_kinds(stable: str, before: dict[tuple[int, str], type[Any]], module: ModuleType) -> None:
    """Undo an import that changed the fields of a part or event kind it registered before, and refuse it.

    The stable name makes core take the new class as the same kind (`is_redefinition`), and serializing a history
    that holds a part or event made by the earlier class rebuilds it as the new one, field by field: an added field
    would raise there, at save time, and a removed one would be dropped (#19736). Refusing keeps the failure at the
    reload, where it says what to do. Only field names are compared, the effective ones, inherited ones included: a
    type can't be compared across imports, since a class the drop-in defines is a new object on each one, so a
    change to a field's type alone still goes through. The
    earlier classes are registered again and this import is forgotten. Relax this once #19736 makes core serialize
    such a value as itself.

    Only the public registries in `_KIND_REGISTRIES` are restored. Core's typed tool-part registries are private,
    and their fields can't change on a redefinition (core refuses added fields), but a refused or failed import still
    leaves them pointing at its class.
    """
    after = _registered_kinds(stable)
    changed = sorted(
        {
            kind.__qualname__
            for key, kind in after.items()
            if key in before and _field_names(before[key]) != _field_names(kind)
        }
    )
    if not changed:
        return
    _restore_kinds(stable, before)
    forget_file(module)
    raise ChangedKindError(f'Restart Pax to load the changed fields of {", ".join(changed)}.')


def _restore_kinds(stable: str, before: dict[tuple[int, str], type[Any]]) -> None:
    """Register `before`'s classes again for the kinds a drop-in's import took over, and drop the ones it added."""
    for index, tag in _registered_kinds(stable):
        registry = _KIND_REGISTRIES[index]
        if (index, tag) in before:
            registry[tag] = before[index, tag]
        else:
            del registry[tag]


def forget_file(module: ModuleType | None) -> None:
    """Take a module `import_file` made, its package, and every module imported under it out of `sys.modules`.

    Any other module stays. A single file's stable name passes to the newest import of it that is still live, so the
    classes of every live import resolve through `sys.modules`; it goes once none is left.
    """
    if module is None:
        return
    spec = module.__spec__
    namespace = '' if spec is None else spec.name.partition('.')[0]
    if not namespace.startswith(f'{_FOLDER_PACKAGE}_'):
        return
    stable = module.__name__
    if module in (holders := _holders.get(stable, [])):
        holders.remove(module)
        if holders:
            sys.modules[stable] = holders[-1]
        else:
            del _holders[stable]
            sys.modules.pop(stable, None)
    for cached in list(sys.modules):
        if cached == namespace or cached.startswith(namespace + '.'):
            del sys.modules[cached]


class _CapabilityPlugin(Plugin[NoSettings, DepsT]):
    """A capability class declared directly, `package.module:Capability`, with its settings as keyword arguments."""

    def __init__(self, host: PluginHost[DepsT], capability: AbstractCapability[DepsT]) -> None:
        super().__init__(host, NoSettings())
        self.capability = capability

    def get_capabilities(self) -> Sequence[AgentCapability[DepsT]]:
        return (self.capability,)


def _target(module: ModuleType, declaration: PluginSettings) -> object:
    """What the declaration's factory names in `module`: a `Plugin` or capability class, if it is valid."""
    attr = declaration.factory.partition(':')[2]
    return getattr(module, attr, None) if attr else _plugin_class(module, declaration.factory)


def scope(module: ModuleType, declaration: PluginSettings) -> PluginScope:
    """The declared plugin's `Plugin.scope`, read before building it; a capability class is per session."""
    target = _target(module, declaration)
    return target.scope if isinstance(target, type) and issubclass(target, Plugin) else 'session'


def shapes_context(module: ModuleType, declaration: PluginSettings) -> bool:
    """The declared `Plugin.shapes_context`, read without building it; a capability class shapes it."""
    target = _target(module, declaration)
    return target.shapes_context if isinstance(target, type) and issubclass(target, Plugin) else True


def credentials(module: ModuleType, declaration: PluginSettings) -> Sequence['KeySlot | SignInMethod']:
    """The declared `Plugin.credentials`, read without building it; a capability class keeps none."""
    target = _target(module, declaration)
    return target.credentials if isinstance(target, type) and issubclass(target, Plugin) else ()


def build(module: ModuleType, declaration: PluginSettings, host: PluginHost[DepsT]) -> Plugin[BaseModel, DepsT]:
    """Build the declared `Plugin` class, or wrap a capability class built from the declaration's settings."""
    attr = declaration.factory.partition(':')[2]
    target = _target(module, declaration)
    if isinstance(target, type) and issubclass(target, Plugin):
        plugin_type: type[Plugin[BaseModel, DepsT]] = target  # pyright: ignore[reportUnknownVariableType]
        return plugin_type.from_host(host)
    if isinstance(target, type) and issubclass(target, AbstractCapability):
        capability_type: type[AbstractCapability[DepsT]] = target  # pyright: ignore[reportUnknownVariableType]
        try:
            get_signature(capability_type).bind(**declaration.settings)
        except TypeError as exc:
            raise CapabilitySettingsError(f'{declaration.factory} does not take these settings: {exc}') from None
        except ValueError:  # No signature to check against, so the constructor decides.
            pass
        capability = capability_type(**declaration.settings)
        return _CapabilityPlugin(host, capability)
    legacy: object = getattr(module, attr or 'activate', None)
    if inspect.isfunction(legacy):
        raise TypeError(
            f'{declaration.factory} is an `activate(host)` function; plugins are now `Plugin` subclasses.'
            ' See "What a plugin declares" in docs/writing-plugins.md.'
        )
    raise TypeError(f'{declaration.factory} is neither a `Plugin` nor a capability class')


def _plugin_class(module: ModuleType, factory: str) -> object:
    """The one public `Plugin` subclass `module` defines, so a declaration can name just the module."""
    found = [name for name, value in vars(module).items() if _declares_plugin(module, name, value)]
    if len(found) > 1:
        raise TypeError(f'{factory} defines several plugins ({", ".join(sorted(found))}); name one as {factory}:CLASS.')
    return getattr(module, found[0]) if found else None


def _declares_plugin(module: ModuleType, name: str, value: object) -> bool:
    return (
        not name.startswith('_')
        and isinstance(value, type)
        and issubclass(value, Plugin)
        and value.__module__ == module.__name__
    )


def settings_capability(plugin: Plugin[BaseModel, DepsT]) -> AbstractCapability[DepsT] | None:
    """The capability built directly from a declaration settings, not a plugin contribution."""
    return plugin.capability if isinstance(plugin, _CapabilityPlugin) else None
