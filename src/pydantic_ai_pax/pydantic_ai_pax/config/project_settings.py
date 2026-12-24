"""Project-local settings: `.pax/settings.json` (with `.clai/settings.json` fallback), found by walking up to the git root."""

from collections.abc import Sequence
from dataclasses import dataclass, field, replace
from pathlib import Path

from pydantic import JsonValue, TypeAdapter

from pydantic_ai_pax.config import (
    PERMISSION_MODES,
    PERMISSIONS_SETTING,
    SETTING_FIELDS,
    SETTING_KEYS,
    USER_ONLY_SETTINGS,
    PluginSettings,
    Settings,
    resolve_settings,
)
from pydantic_ai_pax.config.hooks import HOOKS_FACTORY, PROJECT_HOOKS, HookTable
from pydantic_ai_pax.config.managed import layer_settings, load_managed_settings
from pydantic_ai_pax.config.settings_store import SettingsStore, setting_json

PROJECT_FILE = Path('.pax') / 'settings.json'
"""The file name, relative to any directory between the workspace and the git root."""
_LEGACY_PROJECT_FILE = Path('.clai') / 'settings.json'
"""Fallback project settings path for repositories still using `.clai/settings.json`."""
PROJECT_FILES = (PROJECT_FILE, _LEGACY_PROJECT_FILE)
"""Project settings paths in precedence order."""

_FILE: TypeAdapter[dict[str, JsonValue]] = TypeAdapter(dict[str, JsonValue])
_PLUGINS: TypeAdapter[list[PluginSettings]] = TypeAdapter(list[PluginSettings])
_HOOKS: TypeAdapter[HookTable] = TypeAdapter(HookTable)
SAFE_PROJECT_KEYS = frozenset(key for key in SETTING_FIELDS if key.startswith('display.'))
"""Keys a project file sets at once: how Pax shows things, which cannot change what the agent may do or is told.

Every other key a project file may set waits for `/project approve`: it grants permissions, adds
instructions, picks the model or account, or configures how runs execute. A new key waits too unless
it is added here. The exception is a `run.permissions` no wider than your own, which applies at once.
"""


def widens(key: str, value: JsonValue, *, saved: Settings) -> bool:
    """Whether `value` for `key`, over your `saved` settings, could change what the agent may do or is told.

    Only the `SAFE_PROJECT_KEYS` and a `run.permissions` no wider than your own cannot.
    """
    if key == PERMISSIONS_SETTING:
        # Later modes ask for more, so one at or after yours cannot widen what the agent may do.
        return PERMISSION_MODES.index(value) < PERMISSION_MODES.index(saved.permissions)
    return key not in SAFE_PROJECT_KEYS


@dataclass(frozen=True, kw_only=True)
class ProjectSettings:
    """What the project file contributes. The default instance is what "no file" looks like."""

    path: Path | None = None
    overrides: dict[str, JsonValue] = field(default_factory=dict[str, JsonValue])
    """Validated setting values by `/set` key, ready to layer over the user store.

    The `SAFE_PROJECT_KEYS`, the values `/project approve` approved for this project's root, and a
    `run.permissions` no wider than your own.
    """
    pending: dict[str, JsonValue] = field(default_factory=dict[str, JsonValue])
    """Validated values by `/set` key that are not applied: no approval for this root, or one of another value."""
    approved: frozenset[str] = frozenset()
    """The `/set` keys `/project approve` approved for this project's root with the value the file sets now."""
    plugins: tuple[PluginSettings, ...] = ()
    """Declarations from the file, every one disabled: the user approves each with `/plugins enable`.

    A relative `path` is already made absolute against the project root, the folder holding `.pax` (or `.clai`).
    A `hooks` table is one more, `project_hooks`, which runs it from that root.
    """
    unknown: tuple[str, ...] = ()
    """Keys the `Settings` model does not know; reported once at startup and ignored."""
    locked: tuple[str, ...] = ()
    """The `/set` keys the file sets that the managed settings file locks; reported at startup and ignored."""

    @property
    def root(self) -> Path | None:
        """The folder holding `.pax` (or `.clai`), which approvals are kept for; `None` without a file."""
        return None if self.path is None else self.path.parent.parent

    @property
    def pending_instructions(self) -> str | None:
        """The file's `instructions` while they wait for approval, which Pax sends as the repository's, not yours."""
        text = self.pending.get('run.instructions')
        return text if isinstance(text, str) and text else None

    @property
    def pending_notice(self) -> str | None:
        """The startup notice naming the `pending` keys, or `None` when every key applies."""
        if not self.pending:
            return None
        names = ', '.join(SETTING_FIELDS[key] for key in self.pending)
        return f'Project settings not applied until you approve them with /project approve in a Pax session: {names}'

    @property
    def notices(self) -> list[str]:
        """The startup notices naming the settings left out: the `locked` keys, then the `pending` ones."""
        notices: list[str] = []
        if self.locked:
            names = ', '.join(SETTING_FIELDS[key] for key in self.locked)
            notices.append(f"Ignoring project settings locked by your organization's managed settings: {names}")
        if self.pending_notice is not None:
            notices.append(self.pending_notice)
        return notices


def _present(path: Path) -> bool:
    """Like `exists()`, except a permission failure counts as present: it is a boundary, not an absence."""
    try:
        path.stat()
    except (FileNotFoundError, NotADirectoryError):
        return False
    except OSError:
        return True
    return True


def find_project_file(workspace: Path, name: Path | Sequence[Path] = PROJECT_FILES) -> Path | None:
    """The nearest `name` at or above `workspace` up to the git root, or in `workspace` alone outside a repository.

    Outside a repository no parent folder belongs to the project, so a file in one, such as the home directory, is not
    this project's (#14979). When `name` is a sequence of paths, they are checked in precedence order in each
    directory. An unreadable project file is still returned, so loading it fails loudly rather than silently
    dropping the repository's settings; an unreadable `.git` still ends the walk.
    """
    names = (name,) if isinstance(name, Path) else name
    for directory in repository_directories(workspace):
        for candidate_name in names:
            candidate = directory / candidate_name
            if _present(candidate):
                return candidate
    return None


def repository_directories(workspace: Path) -> list[Path]:
    """`workspace` and its parents up to the nearest git root, nearest first; only `workspace` outside a repository.

    The walk stops at the first `.git`, and an unreadable one still ends it.
    """
    start = workspace.resolve()
    walked: list[Path] = []
    for directory in (start, *start.parents):
        walked.append(directory)
        if _present(directory / '.git'):
            return walked
    return [start]


def _unapproved(plugin: PluginSettings, *, root: Path) -> PluginSettings:
    """`plugin` switched off, with its file anchored to the project `root`.

    Approval saves the declaration to the user store, which every repository shares. A path left
    relative there would resolve against whichever directory Pax starts in next, so another
    repository could put its own file at that path and have it run under this approval.
    """
    update: dict[str, object] = {'enabled': False}
    if plugin.path is not None:
        update['path'] = str(root / plugin.path)
    return plugin.model_copy(update=update)


def _hooks(table: HookTable, *, root: Path) -> tuple[PluginSettings, ...]:
    """The `project_hooks` declaration running `table` from `root`, switched off, or none for an empty table."""
    settings = table.model_dump(mode='json', exclude_defaults=True)
    if not settings:
        return ()
    settings['project'] = str(root)
    return (PluginSettings(id=PROJECT_HOOKS, factory=HOOKS_FACTORY, enabled=False, settings=settings),)


def with_current_approvals(project: ProjectSettings, *, store: SettingsStore | None) -> ProjectSettings:
    """`project` with its keys split again by what `store` approves now; the file is not read again.

    Without a `store`, nothing is approved. Without a file, there is nothing to approve, so `project` stays as it is.
    A key applies unapproved only if it doesn't widen what the user has now: the managed `defaults` with the saved
    settings over them.
    """
    root = project.root
    if root is None:
        return project
    rows = {} if store is None else store.approved_project_settings(root)
    declared = {**project.overrides, **project.pending}
    approved = frozenset(key for key, value in declared.items() if rows.get(key) == setting_json(value))
    saved = (
        None if store is None else layer_settings(store=store.overrides(), project={}, managed=load_managed_settings())
    )
    applied = {
        key: value
        for key, value in declared.items()
        if key in approved or key in SAFE_PROJECT_KEYS or (saved is not None and not widens(key, value, saved=saved))
    }
    return replace(
        project,
        overrides=applied,
        pending={key: value for key, value in declared.items() if key not in applied},
        approved=approved,
    )


def opened_project(
    directory: Path | None, *, launched_in: Path, launch_project: ProjectSettings, store: SettingsStore | None
) -> tuple[Path, ProjectSettings]:
    """Where a session opened beside the launch's works, by default `launched_in`, and its project settings.

    In `launched_in`, `launch_project` with what `store` approves now; elsewhere, the project file there.
    """
    if directory is None or directory == launched_in:
        project = with_current_approvals(launch_project, store=store)
    else:
        project = load_project_settings(directory, store=store)
    return directory or launched_in, project


def load_project_settings(workspace: Path, *, store: SettingsStore | None = None) -> ProjectSettings:
    """Read and validate the project file for `workspace`.

    An unreadable file or a bad value fails startup with the path in the message. An unknown key, or one the
    managed settings file locks, is left out and reported instead.
    A key outside `SAFE_PROJECT_KEYS` applies only with the value `store` approved for the project's
    root, or as a `run.permissions` no wider than `store` holds; without a `store`, none does.
    """
    path = find_project_file(workspace)
    if path is None:
        return ProjectSettings()
    managed = load_managed_settings()
    try:
        raw = _FILE.validate_json(path.read_bytes())
        plugins = _PLUGINS.validate_python(raw.pop('plugins', []))
        hooks = _HOOKS.validate_python(raw.pop('hooks', {}))
        if any(plugin.id == PROJECT_HOOKS or plugin.factory.partition(':')[0] == HOOKS_FACTORY for plugin in plugins):
            raise ValueError(
                f'declare hooks with the `hooks` key, not as a plugin ({PROJECT_HOOKS} or {HOOKS_FACTORY})'
            )
        for name in sorted(USER_ONLY_SETTINGS):
            if name in raw:
                raise ValueError(f'`{name}` is user-only and cannot be set in a project file')
        overrides = {SETTING_KEYS[name]: value for name, value in raw.items() if name in SETTING_KEYS}
        resolve_settings(overrides, stored=True)
    except (OSError, ValueError) as exc:
        raise ValueError(f'{path}: {exc}') from exc
    locked = () if managed is None else tuple(sorted(managed.locked & overrides.keys()))
    root = path.parent.parent
    project = ProjectSettings(
        path=path,
        pending={key: value for key, value in overrides.items() if key not in locked},
        plugins=(*(_unapproved(plugin, root=root) for plugin in plugins), *_hooks(hooks, root=root)),
        unknown=tuple(sorted(raw.keys() - SETTING_KEYS.keys())),
        locked=locked,
    )
    return with_current_approvals(project, store=store)
