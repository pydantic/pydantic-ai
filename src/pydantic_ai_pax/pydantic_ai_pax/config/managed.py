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

import functools
import hashlib
import os
import struct
import sys
import warnings
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any, BinaryIO, Final, Literal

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
    """False when the file can be changed by someone who is not privileged: it applies, but they can change it.

    On POSIX, a user who is not root can write the file or its folder. On Windows, an account other than
    `Administrators`, `SYSTEM` and `TrustedInstaller` owns the file or can write, delete or take over it or its folder,
    or the path leads somewhere else, such as through a junction or symbolic link.
    """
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


def _locked_down(path: Path, file: BinaryIO) -> bool:
    """Whether only privileged accounts can change `path` and its folder.

    On POSIX that is root, as `os.access` says. On Windows, where `os.access` ignores ACLs, it is the owner and DACL of
    the `file` Pax read and of its folder, read through handles that name `path` itself.
    """
    if sys.platform == 'win32':
        return _only_privileged_can_change(path, file)
    if os.geteuid() == 0:
        return True
    return not (os.access(path, os.W_OK) or os.access(path.parent, os.W_OK))


_PRIVILEGED_SIDS: Final = frozenset(
    {
        'S-1-5-18',  # SYSTEM
        'S-1-5-32-544',  # Administrators
        'S-1-5-80-956008885-3418522649-1831038044-1853292631-2271478464',  # TrustedInstaller
    }
)
_WRITE_RIGHTS: Final = (
    0x2  # write data, or add a file to a folder
    | 0x4  # append data, or add a subfolder
    | 0x10  # write extended attributes
    | 0x40  # delete a folder's child
    | 0x100  # write attributes
    | 0x10000  # delete
    | 0x40000  # change the ACL
    | 0x80000  # take ownership
    | 0x10000000  # generic all
    | 0x40000000  # generic write
)
# What lets an account replace the file from its folder, or take the folder over. Adding files and subfolders does
# not: the default `ProgramData` ACL lets every user do that in the folders under it, and none of them can touch
# a file an administrator owns.
_REPLACE_RIGHTS: Final = 0x40 | 0x10000 | 0x40000 | 0x80000 | 0x10000000
_DENY_ACE_TYPES: Final = frozenset({1, 6, 10, 12})
_INHERIT_ONLY: Final = 0x08


@dataclass(frozen=True)
class _WindowsAce:
    sid: str
    mask: int
    inherit_only: bool


@dataclass(frozen=True)
class _WindowsAcl:
    owner: str
    aces: tuple[_WindowsAce, ...] | None
    """`None` for a missing DACL, which lets everyone do anything."""


def _only_privileged_can_change(path: Path, file: BinaryIO) -> bool:
    """Whether the file has a privileged owner and only privileged writers, and so does its folder for the rights that replace the file."""
    try:
        return _privileged_only(_windows_file_acl(file, path), _WRITE_RIGHTS) and _privileged_only(
            _windows_folder_acl(path.parent), _REPLACE_RIGHTS
        )
    except OSError:
        return False


def _privileged_only(acl: _WindowsAcl, rights: int) -> bool:
    """Whether the owner, who can rewrite the ACL, and each account with one of `rights` is privileged.

    Deny entries are ignored, so an account a deny entry blocks still counts as a writer.
    """
    if acl.owner not in _PRIVILEGED_SIDS or acl.aces is None:
        return False
    return all(ace.sid in _PRIVILEGED_SIDS for ace in acl.aces if ace.mask & rights and not ace.inherit_only)


def _windows_file_acl(file: BinaryIO, path: Path) -> _WindowsAcl:  # pragma: lax no cover -- the Windows job runs it
    """The owner and DACL of the open `file`, which must be the file `path` names, not one a junction or link leads to."""
    import msvcrt

    return _windows_acl(getattr(msvcrt, 'get_osfhandle')(file.fileno()), path)


def _windows_folder_acl(folder: Path) -> _WindowsAcl:  # pragma: lax no cover -- the Windows job runs it
    """The owner and DACL of `folder`, opened once, which must be the folder `folder` names."""
    import ctypes

    kernel32 = getattr(ctypes, 'WinDLL')('kernel32', use_last_error=True)
    kernel32.CreateFileW.argtypes = [
        ctypes.c_wchar_p,
        ctypes.c_uint32,
        ctypes.c_uint32,
        ctypes.c_void_p,
        ctypes.c_uint32,
        ctypes.c_uint32,
        ctypes.c_void_p,
    ]
    kernel32.CreateFileW.restype = ctypes.c_void_p
    kernel32.CloseHandle.argtypes = [ctypes.c_void_p]
    # `READ_CONTROL | FILE_READ_ATTRIBUTES`, shared with everyone, `OPEN_EXISTING`, `FILE_FLAG_BACKUP_SEMANTICS`.
    handle = kernel32.CreateFileW(str(folder), 0x20080, 0x7, None, 3, 0x02000000, None)
    if handle is None or handle == ctypes.c_void_p(-1).value:
        raise OSError(f'cannot open {folder}')
    try:
        return _windows_acl(handle, folder)
    finally:
        kernel32.CloseHandle(handle)


def _windows_acl(handle: int, path: Path) -> _WindowsAcl:  # pragma: lax no cover -- the Windows job runs it
    """Read the owner and DACL of an open `handle` with `GetSecurityInfo`; raises `OSError` when Windows refuses.

    It also refuses a handle whose final path is not `path`: a junction or link in `path` leads somewhere else, and
    that place's ACL says nothing about the file Pax would apply.
    """
    import ctypes

    win_dll = getattr(ctypes, 'WinDLL')
    advapi32 = win_dll('advapi32', use_last_error=True)
    kernel32 = win_dll('kernel32', use_last_error=True)
    kernel32.GetFinalPathNameByHandleW.argtypes = [ctypes.c_void_p, ctypes.c_wchar_p, ctypes.c_uint32, ctypes.c_uint32]
    advapi32.GetSecurityInfo.argtypes = [
        ctypes.c_void_p,
        ctypes.c_int,
        ctypes.c_uint32,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
    ]
    final = ctypes.create_unicode_buffer(32768)
    if not kernel32.GetFinalPathNameByHandleW(handle, final, len(final), 0):
        raise OSError(f'cannot find where {path} is')
    final_path = final.value.removeprefix('\\\\?\\')
    if os.path.normcase(final_path) != os.path.normcase(str(path)):
        raise OSError(f'{path} leads to {final_path}')
    owner = ctypes.c_void_p()
    dacl = ctypes.c_void_p()
    descriptor = ctypes.c_void_p()
    # `SE_FILE_OBJECT`, with `OWNER_SECURITY_INFORMATION | DACL_SECURITY_INFORMATION`.
    status = advapi32.GetSecurityInfo(
        handle, 1, 0x5, ctypes.byref(owner), None, ctypes.byref(dacl), None, ctypes.byref(descriptor)
    )
    if status:
        raise OSError(status, f'cannot read the permissions of {path}')

    def sid_text(sid: ctypes.c_void_p) -> str:
        text = ctypes.c_wchar_p()
        if not advapi32.ConvertSidToStringSidW(sid, ctypes.byref(text)):
            raise OSError(f'cannot read an account of {path}')
        try:
            return text.value or ''
        finally:
            kernel32.LocalFree(text)

    try:
        if dacl.value is None:
            return _WindowsAcl(owner=sid_text(owner), aces=None)
        # ACL header: revision, padding, size (u16), ACE count (u16), padding. Each ACE: type, flags, size (u16), mask (u32), SID.
        raw = ctypes.string_at(dacl.value, struct.unpack_from('<H', ctypes.string_at(dacl.value, 4), 2)[0])
        count = struct.unpack_from('<H', raw, 4)[0]
        aces: list[_WindowsAce] = []
        offset = 8
        for _ in range(count):
            ace_type, flags, size = struct.unpack_from('<BBH', raw, offset)
            if ace_type not in _DENY_ACE_TYPES:
                (mask,) = struct.unpack_from('<I', raw, offset + 4)
                sid = sid_text(ctypes.c_void_p(dacl.value + offset + 8))
                aces.append(_WindowsAce(sid=sid, mask=mask, inherit_only=bool(flags & _INHERIT_ONLY)))
            offset += size
        return _WindowsAcl(owner=sid_text(owner), aces=tuple(aces))
    finally:
        kernel32.LocalFree(descriptor)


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
        # One handle: the bytes Pax applies and the permissions it checks come from the same file.
        with path.open('rb') as file:
            raw = file.read()
            locked_down = _locked_down(path, file)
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
        locked_down=locked_down,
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
            from pydantic_ai_pax.ui.rendering.tool_output import terminal_plain_text

            warnings.warn(terminal_plain_text(f'{path}: ignoring defaults.{key}: {exc}'), stacklevel=2)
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
