"""The managed settings file: what an organization sets for the Pax installs it manages.

A client-side control on a machine the user controls: it keeps Pax within an organization's settings, and is read once
at startup. It is not a boundary against someone who can change the file or the code. A hard lock on models or base
URLs belongs in a gateway.

One module holds the format, so a change to it touches one place. The file holds only keys Pax enforces:

```json
{
  "version": "2026-12-01",
  "requirements": {
    "max_permission_mode": "auto",
    "permission_rules": {"deny": ["Bash(curl:*)"], "ask": ["Bash(git push:*)"]},
    "locked": ["run.request_limit"]
  },
  "defaults": {"run.request_limit": 200}
}
```

`defaults` and `locked` name settings by their `/set` keys, such as `run.request_limit`.
"""

import contextlib
import functools
import hashlib
import os
import sys
import uuid
import warnings
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any, Final, Literal

from pydantic import BaseModel, ConfigDict, JsonValue, ValidationError

from pydantic_ai.exceptions import UserError
from pydantic_ai_pax.config import (
    PERMISSION_MODES,
    PERMISSIONS_SETTING,
    SETTING_FIELDS,
    PermissionMode,
    Settings,
    resolve_settings,
)

if TYPE_CHECKING:
    from pydantic_ai_harness.permissions import PermissionRule
    from pydantic_ai_pax.config.project_settings import ProjectSettings
    from pydantic_ai_pax.config.settings_store import SettingsStore

FILE_NAME: Final = 'managed-settings.json'
MODEL_SETTING: Final = 'model'


class ManagedSettingsError(ValueError):
    """The managed settings file cannot be used, or a launch or project file conflicts with it; Pax does not start."""


class ManagedRequirements(BaseModel):
    """What the person running Pax cannot loosen."""

    model_config = ConfigDict(extra='forbid', frozen=True)
    max_permission_mode: PermissionMode | None = None
    """The widest `run.permissions` mode: a stored or typed one wider than this applies clamped to it."""
    permission_rules: dict[Literal['allow', 'ask', 'deny'], list[str]] = {}
    """Managed rules by verdict, as `parse_permission_rules` reads them: `Tool(pattern)` strings."""
    locked: list[str] = []
    """`/set` keys whose value comes from `defaults` and cannot be changed."""


class ManagedSettings(BaseModel):
    """The file's contents."""

    model_config = ConfigDict(extra='forbid', frozen=True)
    version: str | None = None
    """An admin-chosen label for this revision of the file, recorded on spans."""
    requirements: ManagedRequirements = ManagedRequirements()
    defaults: dict[str, JsonValue] = {}
    """Values by `/set` key that apply under the user's own settings, and over Pax's defaults."""


def managed_settings_path() -> Path:
    """Where the managed settings file lives on this platform. There is no environment override.

    `/etc/pax/` on Linux and other POSIX systems, `/Library/Application Support/Pax/` on macOS, and
    `Pax` under `%ProgramData%` on Windows.
    """
    if sys.platform == 'darwin':
        return Path('/Library/Application Support/Pax') / FILE_NAME
    if sys.platform == 'win32':
        return _program_data() / 'Pax' / FILE_NAME
    return Path('/etc/pax') / FILE_NAME


def _program_data() -> Path:  # pragma: no cover -- Windows only
    """Windows' machine-wide `ProgramData` folder, read from the system rather than the launch environment."""
    import ctypes

    path = ctypes.create_unicode_buffer(260)
    # `CSIDL_COMMON_APPDATA`: the folder the system records, which setting `%ProgramData%` doesn't move.
    getattr(ctypes, 'windll').shell32.SHGetFolderPathW(None, 0x23, None, 0, path)
    return Path(path.value or 'C:\\ProgramData')


@dataclass(frozen=True, kw_only=True)
class LoadedManaged:
    """A managed settings file that was read and validated."""

    path: Path
    settings: ManagedSettings
    fingerprint: str
    """`sha256:` and the hex digest of the file's bytes."""
    locked_down: bool
    """False when the current user, who is not root or an elevated administrator, can write the file or its folder: it applies, but anyone can change it."""
    managed_rules: list['PermissionRule[Any]'] = field(default_factory=list['PermissionRule[Any]'])
    """`requirements.permission_rules`, compiled."""
    defaults: dict[str, JsonValue] = field(default_factory=dict[str, JsonValue])
    """The `settings.defaults` that validated, by `/set` key."""

    @property
    def max_permission_mode(self) -> PermissionMode | None:
        """The ceiling on `run.permissions`, or `None`."""
        return self.settings.requirements.max_permission_mode

    @property
    def locked(self) -> frozenset[str]:
        """The `/set` keys that cannot change."""
        return frozenset(self.settings.requirements.locked)

    def locked_message(self) -> str:
        """What a refused write says."""
        return f"Locked by your organization's managed settings ({self.path})."

    def refuse(self, key: str) -> None:
        """Raise unless the user may change `key`."""
        if key in self.locked:
            raise ManagedSettingsError(self.locked_message())

    def clamp(self, mode: PermissionMode) -> PermissionMode:
        """`mode`, no wider than the ceiling."""
        ceiling = self.max_permission_mode
        if ceiling is None:
            return mode
        return mode if PERMISSION_MODES.index(mode) >= PERMISSION_MODES.index(ceiling) else ceiling

    def refuse_mode(self, mode: PermissionMode) -> None:
        """Raise when `mode` is wider than the ceiling."""
        if self.clamp(mode) != mode:
            raise ManagedSettingsError(
                f'{self.locked_message()[:-1]}: permissions may be {self.max_permission_mode} or stricter.'
            )

    def span_attributes(self) -> dict[str, str]:
        """What the session root and each run's span record, so an admin can see the file applied on this machine."""
        attributes = {
            'pax.managed.source': f'file:{self.path}',
            'pax.managed.fingerprint': self.fingerprint,
            'pax.managed.locked_ok': str(self.locked_down).lower(),
        }
        if self.settings.version is not None:
            attributes['pax.managed.version'] = self.settings.version
        return attributes

    def listing(self) -> list[str]:
        """The keys the file sets and the values they have now, one line each, for `pax config show` and `/config`."""
        lines = [f'Managed by your organization ({self.path})']
        if self.settings.version is not None:
            lines.append(f'  version: {self.settings.version}')
        if self.max_permission_mode is not None:
            lines.append(f'  max_permission_mode: {self.max_permission_mode}')
        for verdict, rules in self.settings.requirements.permission_rules.items():
            lines.extend(f'  {verdict}: {rule}' for rule in rules)
        for key, value in self.defaults.items():
            lines.append(f'  {key}: {_json(value)}{" (locked)" if key in self.locked else ""}')
        return lines


def _json(value: JsonValue) -> str:
    from pydantic_ai_pax.config.settings_store import setting_json

    return setting_json(value)


def _locked_down(path: Path) -> bool:
    """Whether only root, or on Windows an elevated administrator, can change `path` and its folder."""
    if sys.platform == 'win32':
        return _is_windows_admin() or not (_can_open_for_writing(path) or _can_create_in(path.parent))
    if os.geteuid() == 0:
        return True
    return not (os.access(path, os.W_OK) or os.access(path.parent, os.W_OK))


# Windows only.
def _is_windows_admin() -> bool:  # pragma: no cover
    import ctypes

    return bool(getattr(ctypes, 'windll').shell32.IsUserAnAdmin())


def _can_open_for_writing(path: Path) -> bool:
    """Try it, as `os.access` ignores ACLs on Windows: opening for append writes nothing."""
    try:
        with path.open('ab'):
            return True
    except OSError:
        return False


def _can_create_in(folder: Path) -> bool:
    """Create and remove one named file, not a `tempfile` one: on Windows, `tempfile` before Python 3.13.13 and 3.14.4 retries a denied create up to `os.TMP_MAX` times."""
    probe = folder / f'.pax-write-check-{uuid.uuid4().hex}'
    try:
        os.close(os.open(probe, os.O_CREAT | os.O_EXCL | os.O_WRONLY))
    except OSError:
        return False
    # The create already showed the folder is writable; a delete that fails changes nothing.
    with contextlib.suppress(OSError):
        probe.unlink()
    return True


def load_managed_settings(path: Path | None = None) -> LoadedManaged | None:
    """Read and validate the managed settings file; `None` when there is none.

    Without a `path`, the file at `managed_settings_path()` is read once per process, as Pax reads it at startup only:
    later calls return that result, so an edit applies at the next start and a bad `defaults` key warns once.

    An unreadable file, a file that is not valid JSON or does not match the format, an unknown key outside
    `defaults`, a bad rule string, and a bad `locked` entry raise `ManagedSettingsError`, which stops Pax
    starting. A `defaults` key Pax does not know, or a value it rejects, is dropped with a warning.
    """
    return _startup(managed_settings_path()) if path is None else _read(path)


@functools.cache
def _startup(path: Path) -> LoadedManaged | None:
    return _read(path)


def _read(path: Path) -> LoadedManaged | None:
    try:
        raw = path.read_bytes()
    except (FileNotFoundError, NotADirectoryError):
        return None
    except OSError as exc:
        raise ManagedSettingsError(f'{path}: {exc}') from exc
    try:
        settings = ManagedSettings.model_validate_json(raw)
    except ValidationError as exc:
        problems = '; '.join(
            f'{".".join(str(part) for part in error["loc"]) or "the file"}: {error["msg"]}' for error in exc.errors()
        )
        raise ManagedSettingsError(f'{path}: {problems}') from exc
    defaults = _valid_defaults(settings.defaults, path=path)
    _check_locked(settings.requirements.locked, defaults, path=path)
    return LoadedManaged(
        path=path,
        settings=settings,
        fingerprint=f'sha256:{hashlib.sha256(raw).hexdigest()}',
        locked_down=_locked_down(path),
        managed_rules=_compile_rules(settings.requirements.permission_rules, path=path),
        defaults=defaults,
    )


def _compile_rules(
    rules: Mapping[Literal['allow', 'ask', 'deny'], list[str]], *, path: Path
) -> list['PermissionRule[Any]']:
    from pydantic_ai_harness.permissions import parse_permission_rules

    try:
        return parse_permission_rules(rules)
    except (UserError, ValueError) as exc:
        raise ManagedSettingsError(f'{path}: requirements.permission_rules: {exc}') from exc


def _valid_defaults(defaults: Mapping[str, JsonValue], *, path: Path) -> dict[str, JsonValue]:
    """The `defaults` Pax accepts; each other key is dropped with a warning, and the rest still apply."""
    valid: dict[str, JsonValue] = {}
    for key, value in defaults.items():
        try:
            if key not in SETTING_FIELDS:
                raise ValueError('not a setting Pax knows')
            resolve_settings({key: value}, stored=True)
        except ValueError as exc:
            warnings.warn(f'{path}: ignoring defaults.{key}: {exc}', stacklevel=2)
        else:
            valid[key] = value
    return valid


def _check_locked(locked: list[str], defaults: Mapping[str, JsonValue], *, path: Path) -> None:
    for key in locked:
        if key not in SETTING_FIELDS:
            problem = 'not a setting Pax knows'
        elif key == PERMISSIONS_SETTING:
            problem = 'cannot be locked: requirements.max_permission_mode sets its ceiling'
        elif key == MODEL_SETTING:
            problem = 'cannot be locked: a later version adds model requirements, which are the way to limit models'
        elif key not in defaults:
            problem = 'needs a valid value in defaults'
        else:
            continue
        raise ManagedSettingsError(f'{path}: requirements.locked {key}: {problem}')


FLAG_NAMES: Final = {'run.request_limit': '--request-limit'}
"""The launch flags that set a setting, by `/set` key, for the message that refuses one."""


def layer_settings(
    *,
    store: Mapping[str, JsonValue],
    project: Mapping[str, JsonValue],
    flags: Mapping[str, JsonValue] | None = None,
    implied: Mapping[str, JsonValue] | None = None,
    managed: LoadedManaged | None = None,
) -> Settings:
    """Merge the layers, lowest to highest.

    `Settings()` defaults, the managed `defaults`, the user `store`, the `project` file's approved keys, the launch
    `flags`, then the managed `locked` keys, from `defaults`. `implied` are values a launch option such as `--agent`
    implies, which sit with the flags but do not conflict with a lock: the lock wins. A flag that names a locked
    key raises `ManagedSettingsError`.
    """
    flags = flags or {}
    implied = implied or {}
    layers: list[Mapping[str, JsonValue]] = [store, project, {**implied, **flags}]
    if managed is not None:
        for key in flags.keys() & managed.locked:
            raise ManagedSettingsError(
                f"{FLAG_NAMES.get(key, key)} sets {key}, which is locked by your organization's managed settings "
                f'({managed.path}).'
            )
        layers.insert(0, managed.defaults)
        layers.append({key: managed.defaults[key] for key in managed.locked})
    overrides: dict[str, JsonValue] = {}
    for values in layers:
        overrides |= values
    return resolve_settings(overrides, stored=True)


@dataclass(frozen=True)
class LaunchSettings:
    """The settings Pax starts with beside a project file: the user's store, the project's, launch flags, then the managed layers.

    Call it with the `ProjectSettings` to resolve the `Settings`.
    """

    store: 'SettingsStore'
    flags: Mapping[str, JsonValue] = field(default_factory=dict[str, JsonValue])
    """Settings the user's launch flags name, by `/set` key; one the managed file locks refuses the launch."""
    implied: Mapping[str, JsonValue] = field(default_factory=dict[str, JsonValue])
    """Settings a launch option such as `--agent` implies; a lock wins over them."""
    managed: LoadedManaged | None = None
    agent_model: bool = False
    """The agent supplies its own model, so `model` stays unset."""

    def __call__(self, project: 'ProjectSettings') -> Settings:
        settings = layer_settings(
            store=self.store.overrides(),
            project=project.overrides,
            flags=self.flags,
            implied=self.implied,
            managed=self.managed,
        )
        return settings.model_copy(update={'model': None}) if self.agent_model else settings
