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
from pydantic_ai_harness._typeguards import is_str_keyed_dict
from pydantic_ai_harness.dynamic_output._codegen import (
    OutputModelError,
    generate_pydantic_model,
    normalize_schema_name,
)
from pydantic_ai_harness.dynamic_output._lint import lint_json_schema

OutputModelStatus = Literal['active', 'inactive']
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


def _resolved_root_schema(schema: Mapping[str, object]) -> Mapping[str, object]:
    """Resolve a root `$ref` into `$defs` (emitted by Pydantic for self-recursive models)."""
    ref = schema.get('$ref')
    defs = schema.get('$defs')
    if isinstance(ref, str) and ref.startswith('#/$defs/') and is_str_keyed_dict(defs):
        target = defs.get(ref.removeprefix('#/$defs/'))
        assert is_str_keyed_dict(target)
        return target
    return schema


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
            root_schema = _resolved_root_schema(model_cls.model_json_schema(by_alias=False))
            if root_schema.get('type') != 'object':
                raise OutputModelError(
                    f'Model {model_cls.__name__!r} must produce an object JSON schema, got {root_schema.get("type")!r}.'
                )
    except OutputModelError:
        raise
    except Exception as exc:
        raise OutputModelError(f'Failed to load output model from {str(file)!r}: {type(exc).__name__}: {exc}') from exc
    return model_cls


def module_path(directory: Path, module_file: str) -> Path:
    """Resolve `module_file` directly under `directory`, rejecting path traversal and non-`.py` names."""
    path = directory / module_file
    if path.parent != directory or path.suffix != '.py':
        raise OutputModelError(f'Module file {module_file!r} is not a `.py` file in the directory.')
    return path


def load_model_from_source(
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
        previous = _MODEL_CACHE.get(cache_key)
        _MODEL_CACHE[cache_key] = (stamp, model_cls)
    if previous is not None and previous[1].__module__ != model_cls.__module__:
        old_mod = previous[1].__module__
        sys.modules.pop(old_mod, None)
        with _LOAD_LOCKS_GUARD:
            _LOAD_LOCKS.pop(old_mod, None)
    return model_cls


def read_module_source(directory: Path, module_file: str) -> tuple[str, tuple[int, int], str]:
    """Read `module_file` under `directory`, returning `(resolved_path, (mtime_ns, size), source)`."""
    path = module_path(directory, module_file)
    try:
        resolved = path.resolve()
        stat = resolved.stat()
        source = resolved.read_text(encoding='utf-8')
    except (OSError, UnicodeDecodeError) as exc:
        raise OutputModelError(f'Output model file {str(path)!r} could not be read: {exc}') from exc
    return str(resolved), (stat.st_mtime_ns, stat.st_size), source


def _load_manifest(directory: Path, *, for_update: bool = False) -> _Manifest:
    """Read `manifest.json`; unreadable manifests read as empty, or raise `UserError` when `for_update=True`."""
    path = directory / 'manifest.json'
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


def _save_manifest(directory: Path, manifest: _Manifest) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(dir=directory, prefix='manifest.', suffix='.json.tmp')
    try:
        with os.fdopen(fd, 'w', encoding='utf-8') as tmp:
            tmp.write(manifest.model_dump_json(indent=2))
        os.replace(tmp_name, directory / 'manifest.json')
    except BaseException:
        os.unlink(tmp_name)
        raise


def _record_load_error(directory: Path, loaded: OutputModelRecord, digest: str | None, error: str | None) -> None:
    with _directory_lock(directory):
        manifest = _load_manifest(directory)
        # Loop falls through without saving only if another thread replaced the entry mid-load.
        for index, record in enumerate(manifest.models):  # pragma: no branch
            if record == loaded and _source_digest(directory, record) == digest:
                manifest.models[index] = record.model_copy(
                    update={'last_error': error, 'updated_at': datetime.now(UTC)}
                )
                _save_manifest(directory, manifest)
                return


def load_record(store: OutputModelStore, record: OutputModelRecord) -> tuple[type[BaseModel], tuple[int, int]]:
    """Load `record` from `store`, recording or clearing `last_error`, and return `(model_cls, (mtime_ns, size))`."""
    digest = _source_digest(store.directory, record)
    try:
        resolved_path, stamp, source = read_module_source(store.directory, record.module_file)
        model_cls = load_model_from_source(
            resolved_path=resolved_path,
            source=source,
            class_name=record.class_name,
            stamp=stamp,
        )
    except OutputModelError as exc:
        if record.last_error != str(exc):
            _record_load_error(store.directory, record, digest, str(exc))
        raise
    if record.last_error is not None:
        _record_load_error(store.directory, record, digest, None)
    return model_cls, stamp


def _source_digest(directory: Path, record: OutputModelRecord) -> str | None:
    try:
        return hashlib.sha256(module_path(directory, record.module_file).read_bytes()).hexdigest()
    except (OutputModelError, OSError):
        return None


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

    def author(
        self,
        name: str,
        json_schema: Mapping[str, object],
    ) -> AuthoredOutputModel:
        """Lint, compile, validate, persist, and activate a new version of `name`.

        The store keeps at most one active output model at a time: authoring any schema
        (whether a new version of the same name or a different name) marks any previously
        active entry `'inactive'`. Raises `ValueError` for an invalid name, `OutputModelError`
        for blocking lint, code-generation, or load errors, and `UserError` if `manifest.json`
        cannot be read. Failed drafts do not write a file, bump the version, or deactivate the
        current model.
        """
        slug, desired_class = normalize_schema_name(name)
        lint = lint_json_schema(json_schema)
        if not lint.ok:
            raise OutputModelError('; '.join(lint.errors))

        source = generate_pydantic_model(lint.normalized_json, class_name=desired_class)
        _load_manifest(self.directory, for_update=True)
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
                manifest = _load_manifest(self.directory, for_update=True)
                version = max((r.version for r in manifest.models if r.name == slug), default=0) + 1
                module_file = f'{slug}.v{version}.py'
                target = self.directory / module_file
                now = datetime.now(UTC)
                for existing in manifest.models:
                    if existing.status == 'active':
                        existing.status = 'inactive'
                        existing.updated_at = now
                record = OutputModelRecord(
                    name=slug,
                    version=version,
                    module_file=module_file,
                    class_name=actual_class_name,
                    status='active',
                    created_at=now,
                    updated_at=now,
                )
                manifest.models.append(record)
                os.replace(candidate, target)
                try:
                    _save_manifest(self.directory, manifest)
                except BaseException:
                    target.unlink(missing_ok=True)
                    raise
                return AuthoredOutputModel(record=record, source=source, warnings=list(lint.warnings))
        finally:
            shutil.rmtree(staging, ignore_errors=True)

    def deactivate(self, name: str | None = None, *, module_file: str | None = None) -> bool:
        """Mark the active output schema (or the named / specific-file active schema) as `'inactive'`.

        Returns whether an active schema was deactivated.
        """
        slug: str | None = None
        if name is not None:
            try:
                slug, _ = normalize_schema_name(name)
            except ValueError:
                return False
        with _directory_lock(self.directory):
            manifest = _load_manifest(self.directory, for_update=True)
            now = datetime.now(UTC)
            deactivated = False
            for record in manifest.models:
                if (
                    record.status == 'active'
                    and (slug is None or record.name == slug)
                    and (module_file is None or record.module_file == module_file)
                ):
                    record.status = 'inactive'
                    record.updated_at = now
                    deactivated = True
            if deactivated:
                _save_manifest(self.directory, manifest)
            return deactivated

    def list_all(self) -> list[OutputModelRecord]:
        """Return every manifest entry in insertion order."""
        return _load_manifest(self.directory).models

    def active_record(self) -> OutputModelRecord | None:
        """Return the currently active manifest entry, or `None` when none is active."""
        active = [record for record in _load_manifest(self.directory).models if record.status == 'active']
        return active[-1] if active else None
