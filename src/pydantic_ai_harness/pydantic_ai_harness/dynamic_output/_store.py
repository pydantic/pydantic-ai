"""Disk-backed versioned store for runtime-authored Pydantic output models.

Each authored version is a plain, hand-editable `<name>.v<version>.py` file under `directory`,
indexed by a sibling `manifest.json` written atomically. The in-process module cache is keyed
by `(resolved_path, mtime_ns, size)` so hand-edits on disk are picked up on the next load.

Every store over one directory in this process shares a lock around manifest updates so concurrent
writes do not drop each other's entries. Code generation and module execution run outside that
lock. Separate processes are not coordinated.
"""

from __future__ import annotations

import hashlib
import os
import shutil
import sys
import tempfile
import threading
import uuid
from collections.abc import Generator, Mapping
from contextlib import AbstractContextManager, contextmanager, nullcontext
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from types import ModuleType
from typing import Literal, TypeGuard

from pydantic import BaseModel, ValidationError

from pydantic_ai.exceptions import UserError
from pydantic_ai_harness.dynamic_output._codegen import (
    OutputModelError,
    generate_pydantic_model,
    normalize_schema_name,
)
from pydantic_ai_harness.dynamic_output._lint import lint_json_schema

OutputModelStatus = Literal['draft', 'active', 'inactive']
"""Lifecycle status of an authored output model version in `manifest.json`."""

_DIRECTORY_LOCKS: dict[Path, threading.Lock] = {}
_DIRECTORY_LOCKS_GUARD = threading.Lock()

_LOAD_LOCKS: dict[str, threading.RLock] = {}
_LOAD_LOCKS_GUARD = threading.Lock()

_MODEL_CACHE: dict[tuple[Path, str], tuple[tuple[int, int], type[BaseModel]]] = {}
_MODEL_CACHE_GUARD = threading.Lock()


def _directory_lock(directory: Path) -> threading.Lock:
    """The lock shared by every store over `directory` in this process."""
    key = directory.resolve()
    with _DIRECTORY_LOCKS_GUARD:
        return _DIRECTORY_LOCKS.setdefault(key, threading.Lock())


def _load_lock(name: str) -> threading.RLock:
    """Reentrant lock serializing concurrent `sys.modules` registration of the same module name."""
    with _LOAD_LOCKS_GUARD:
        return _LOAD_LOCKS.setdefault(name, threading.RLock())


def _is_model_subclass(obj: object) -> TypeGuard[type[BaseModel]]:
    return isinstance(obj, type) and issubclass(obj, BaseModel) and obj is not BaseModel


def _module_name(resolved: str, code: bytes) -> str:
    digest = hashlib.sha256(resolved.encode() + b'\0' + code).hexdigest()[:12]
    return f'_dynamic_output_{Path(resolved).stem}_{digest}'


@contextmanager
def _registered(module: ModuleType, *, keep: bool) -> Generator[None]:
    """Register `module` in `sys.modules` so Pydantic resolves forward annotations during and after load."""
    name = module.__name__
    previous = {name: sys.modules[name]} if name in sys.modules else None
    sys.modules[name] = module
    kept = False
    try:
        yield
        kept = keep
    finally:
        if not kept and sys.modules.get(name) is module:
            if previous is None:
                del sys.modules[name]
            else:
                sys.modules.update(previous)


def _find_model_in_module(module: ModuleType, class_name: str | None) -> type[BaseModel]:
    """Locate the target `BaseModel` subclass in `module`.

    When `class_name` is given, looks up that exact attribute (for loading persisted or hand-edited modules).
    When `class_name` is `None`, selects the last `BaseModel` subclass defined in the module (which
    `datamodel-code-generator` emits as the root model after any `$defs` helper models).
    """
    if class_name is not None:
        obj: object = module.__dict__.get(class_name)
        if not _is_model_subclass(obj) or obj.__module__ != module.__name__:
            raise OutputModelError(
                f'Model class {class_name!r} was not found as a `BaseModel` subclass in {module.__file__!r}.'
            )
        return obj

    found = [obj for obj in module.__dict__.values() if _is_model_subclass(obj) and obj.__module__ == module.__name__]
    if not found:
        raise OutputModelError(f'No `BaseModel` subclass found in {module.__file__!r}.')
    return found[-1]


def _load_model_from_bytes(
    code: bytes,
    *,
    file: Path,
    class_name: str | None,
    keep: bool,
    resolved_str: str | None = None,
) -> type[BaseModel]:
    """Compile and execute `code` as `file`, returning the validated root `BaseModel` subclass."""
    try:
        resolved = resolved_str if resolved_str is not None else str(file.resolve())
        mod_name = _module_name(resolved, code) if keep else f'_dynamic_output_validation_{uuid.uuid4().hex}'
        module = ModuleType(mod_name)
        module.__file__ = resolved
        compiled = compile(code, str(file), 'exec', dont_inherit=True)
        turn: AbstractContextManager[object] = _load_lock(mod_name) if keep else nullcontext()
        with turn, _registered(module, keep=keep):
            exec(compiled, module.__dict__)
            model_cls = _find_model_in_module(module, class_name)
            model_cls.model_rebuild()
            schema = model_cls.model_json_schema(by_alias=False)
            if schema.get('type') != 'object':
                raise OutputModelError(
                    f'Model {model_cls.__name__!r} must produce an object JSON schema, got {schema.get("type")!r}.'
                )
    except (OutputModelError, KeyboardInterrupt):
        raise
    except BaseException as exc:
        raise OutputModelError(f'Failed to load output model from {str(file)!r}: {type(exc).__name__}: {exc}') from exc
    return model_cls


class OutputModelRecord(BaseModel):
    """Manifest entry for one persisted version of an authored output model."""

    name: str
    version: int
    module_file: str
    class_name: str
    status: OutputModelStatus = 'active'
    created_at: datetime
    updated_at: datetime
    last_error: str | None = None


class AuthoredOutputModel(BaseModel):
    """Result returned when a schema is compiled, validated, and persisted to the store."""

    record: OutputModelRecord
    source: str
    warnings: list[str] = []


class _Manifest(BaseModel):
    models: list[OutputModelRecord] = []


@dataclass
class OutputModelStore:
    """Read/write versioned store of `<name>.v<version>.py` output models under `directory`."""

    directory: Path

    @property
    def _manifest_path(self) -> Path:
        return self.directory / 'manifest.json'

    def module_path(self, module_file: str) -> Path:
        """Resolve `module_file` directly under `directory`, rejecting path traversal and non-`.py` names."""
        path = self.directory / module_file
        if path.parent != self.directory or path.suffix != '.py':
            raise OutputModelError(f'Module file {module_file!r} is not a `.py` file in the directory.')
        return path

    def _load_manifest(self, *, for_update: bool = False) -> _Manifest:
        """Read `manifest.json`; unreadable manifests read as empty, or raise `UserError` when `for_update=True`."""
        path = self._manifest_path
        if not path.exists():
            return _Manifest()
        try:
            return _Manifest.model_validate_json(path.read_text(encoding='utf-8'))
        except (OSError, ValidationError, ValueError) as exc:
            if for_update:
                raise UserError(
                    f'The dynamic output manifest {str(path)!r} cannot be read ({type(exc).__name__}), '
                    'so it was left unchanged. Repair or remove it before updating output schemas.'
                ) from exc
            return _Manifest()

    def _save_manifest(self, manifest: _Manifest) -> None:
        self.directory.mkdir(parents=True, exist_ok=True)
        fd, tmp_name = tempfile.mkstemp(dir=self.directory, prefix='manifest.', suffix='.json.tmp')
        try:
            with os.fdopen(fd, 'w', encoding='utf-8') as tmp:
                tmp.write(manifest.model_dump_json(indent=2))
            os.replace(tmp_name, self._manifest_path)
        except BaseException:
            os.unlink(tmp_name)
            raise

    def author(
        self,
        name: str,
        json_schema: Mapping[str, object],
        *,
        activate: bool = True,
    ) -> AuthoredOutputModel:
        """Lint, compile, validate, and persist a new version of `name`.

        Raises `ValueError` for an invalid name, `OutputModelError` for blocking lint,
        code-generation, or load errors, and `UserError` if `manifest.json` cannot be read.
        Failed drafts do not write a file, bump the version, or deactivate the current model.
        """
        slug, desired_class = normalize_schema_name(name)
        lint = lint_json_schema(json_schema)
        if not lint.ok:
            raise OutputModelError('; '.join(lint.errors))

        source = generate_pydantic_model(json_schema, class_name=desired_class)
        self._load_manifest(for_update=True)
        self.directory.mkdir(parents=True, exist_ok=True)

        staging = Path(tempfile.mkdtemp(dir=self.directory, prefix='.candidate-'))
        candidate = staging / f'{slug}.py'
        try:
            candidate.write_text(source, encoding='utf-8')
            root_cls = _load_model_from_bytes(
                source.encode('utf-8'), file=self.directory / f'{slug}.py', class_name=None, keep=False
            )
            actual_class_name = root_cls.__name__

            with _directory_lock(self.directory):
                manifest = self._load_manifest(for_update=True)
                version = max((r.version for r in manifest.models if r.name == slug), default=0) + 1
                module_file = f'{slug}.v{version}.py'
                target = self.directory / module_file
                now = datetime.now(UTC)
                if activate:
                    for existing in manifest.models:
                        if existing.status == 'active':
                            existing.status = 'inactive'
                            existing.updated_at = now
                record = OutputModelRecord(
                    name=slug,
                    version=version,
                    module_file=module_file,
                    class_name=actual_class_name,
                    status='active' if activate else 'draft',
                    created_at=now,
                    updated_at=now,
                )
                manifest.models.append(record)
                os.replace(candidate, target)
                try:
                    self._save_manifest(manifest)
                except BaseException:
                    target.unlink(missing_ok=True)
                    raise
                return AuthoredOutputModel(record=record, source=source, warnings=list(lint.warnings))
        finally:
            shutil.rmtree(staging, ignore_errors=True)

    def activate(self, name: str, *, version: int | None = None) -> OutputModelRecord:
        """Activate a persisted version of `name` (latest version when `version` is `None`)."""
        slug, _ = normalize_schema_name(name)
        manifest = self._load_manifest(for_update=True)
        target_record = self._find_record(manifest, slug, version)
        if target_record is None:
            suffix = f' v{version}' if version is not None else ''
            raise OutputModelError(f'No output schema {slug!r}{suffix} found in store.')

        # Validate that the file loads cleanly outside the directory lock before flipping active status.
        self.load_model_type(target_record.module_file, target_record.class_name)

        with _directory_lock(self.directory):
            manifest = self._load_manifest(for_update=True)
            locked_target = self._find_record(manifest, slug, target_record.version)
            # Only reachable if another thread removes the entry between validation and acquiring the lock.
            if locked_target is None:  # pragma: no cover
                raise OutputModelError(f'Output schema {slug!r} v{target_record.version} was removed.')
            now = datetime.now(UTC)
            for existing in manifest.models:
                if existing.status == 'active' and existing is not locked_target:
                    existing.status = 'inactive'
                    existing.updated_at = now
            locked_target.status = 'active'
            locked_target.last_error = None
            locked_target.updated_at = now
            self._save_manifest(manifest)
            return locked_target

    def deactivate(self, name: str | None = None) -> bool:
        """Mark the active output schema (or the named active schema) as `'inactive'`.

        Returns whether an active schema was deactivated.
        """
        slug: str | None = None
        if name is not None:
            try:
                slug, _ = normalize_schema_name(name)
            except ValueError:
                return False
        with _directory_lock(self.directory):
            manifest = self._load_manifest(for_update=True)
            now = datetime.now(UTC)
            deactivated = False
            for record in manifest.models:
                if record.status == 'active' and (slug is None or record.name == slug):
                    record.status = 'inactive'
                    record.updated_at = now
                    deactivated = True
            if deactivated:
                self._save_manifest(manifest)
            return deactivated

    def list_all(self) -> list[OutputModelRecord]:
        """Return every manifest entry in insertion order."""
        return self._load_manifest().models

    def active_record(self) -> OutputModelRecord | None:
        """Return the currently active manifest entry, or `None` when none is active."""
        active = [record for record in self._load_manifest().models if record.status == 'active']
        return active[-1] if active else None

    def load_model_from_source(
        self,
        *,
        resolved_path: str,
        source: str,
        class_name: str,
        stamp: tuple[int, int],
    ) -> type[BaseModel]:
        """Compile and cache `class_name` from already-read module `source` with no filesystem I/O."""
        resolved = Path(resolved_path)
        cache_key = (resolved, class_name)
        with _MODEL_CACHE_GUARD:
            cached = _MODEL_CACHE.get(cache_key)
            if cached is not None and cached[0] == stamp:
                return cached[1]

        model_cls = _load_model_from_bytes(
            source.encode('utf-8'),
            file=resolved,
            class_name=class_name,
            keep=True,
            resolved_str=resolved_path,
        )
        with _MODEL_CACHE_GUARD:
            _MODEL_CACHE[cache_key] = (stamp, model_cls)
        return model_cls

    def load_model_type(self, module_file: str, class_name: str) -> type[BaseModel]:
        """Load `class_name` from `module_file`, caching by `(resolved_path, mtime_ns, size)`.

        Runs the module code in this process without checking workspace authority; call only on a
        directory whose contents you trust.
        """
        path = self.module_path(module_file)
        try:
            resolved = path.resolve()
            stat = resolved.stat()
            source = resolved.read_text(encoding='utf-8')
        except OSError as exc:
            raise OutputModelError(f'Output model file {str(path)!r} could not be read: {exc}') from exc

        return self.load_model_from_source(
            resolved_path=str(resolved),
            source=source,
            class_name=class_name,
            stamp=(stat.st_mtime_ns, stat.st_size),
        )

    def load_record(self, record: OutputModelRecord) -> type[BaseModel]:
        """Load the model for `record`, recording or clearing `last_error` in `manifest.json`.

        Runs the module code in this process without checking workspace authority; call only after
        checking authority on `directory` and `record.module_file`.
        """
        digest = self._source_digest(record)
        try:
            model_cls = self.load_model_type(record.module_file, record.class_name)
        except OutputModelError as exc:
            if record.last_error != str(exc):
                self._record_load_error(record, digest, str(exc))
            raise
        if record.last_error is not None:
            self._record_load_error(record, digest, None)
        return model_cls

    def active_output_type(self) -> type[BaseModel] | None:
        """Load and return the currently active `type[BaseModel]`, or `None` if none is active.

        Picks up hand-edits on disk automatically via the `(path, mtime_ns, size)` cache.
        When loading fails, records `last_error` in `manifest.json` and raises `OutputModelError`;
        when a previously broken file is fixed and loads again, clears `last_error`.

        Runs the module code in this process without checking workspace authority; use
        `DynamicOutput.active_output_type(workspace)` when checking a workspace trust boundary.
        """
        record = self.active_record()
        return self.load_record(record) if record is not None else None

    @staticmethod
    def _find_record(manifest: _Manifest, slug: str, version: int | None) -> OutputModelRecord | None:
        matches = [r for r in manifest.models if r.name == slug and (version is None or r.version == version)]
        if not matches:
            return None
        return max(matches, key=lambda r: r.version)

    def _source_digest(self, record: OutputModelRecord) -> str | None:
        try:
            return hashlib.sha256(self.module_path(record.module_file).read_bytes()).hexdigest()
        except (OutputModelError, OSError):
            return None

    def _record_load_error(self, loaded: OutputModelRecord, digest: str | None, error: str | None) -> None:
        with _directory_lock(self.directory):
            manifest = self._load_manifest()
            # Loop falls through without saving only if another thread replaced the entry mid-load.
            for index, record in enumerate(manifest.models):  # pragma: no branch
                if record == loaded and self._source_digest(record) == digest:
                    manifest.models[index] = record.model_copy(
                        update={'last_error': error, 'updated_at': datetime.now(UTC)}
                    )
                    self._save_manifest(manifest)
                    return
