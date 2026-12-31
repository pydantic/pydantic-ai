"""Crash-safe tracking and cleanup of external resources allocated by capabilities.

When a capability provisions an external resource (such as a cloud sandbox or local container),
the process can die between sending the create request and recording its ID. A
[`ResourceLedger`][pydantic_ai_harness.resource_ledger.ResourceLedger] records the resource's
identity *before* the create request is sent (`open`), updates it with confirmed provider data
once creation succeeds (`attach`), atomically claims entries before destructive cleanup
(`claim_for_release`), and removes them once cleanup has completed (`close`).

Capabilities that allocate tracked resources implement
[`HoldsResources`][pydantic_ai_harness.resource_ledger.HoldsResources], exposing `provider` and
`release(entry)`. Applications use:

- [`release_owner_resources`][pydantic_ai_harness.resource_ledger.release_owner_resources] when
  deleting an owner (such as a conversation), and
- [`sweep_abandoned_resources`][pydantic_ai_harness.resource_ledger.sweep_abandoned_resources] on
  a periodic timer to clean up abandoned unattached entries past `min_unattached_age` (and retry
  any previously claimed releases) without touching live attached resources or creates still in flight.
"""

from __future__ import annotations as _annotations

import dataclasses
import inspect
from abc import ABC, abstractmethod
from collections.abc import Awaitable, Callable, Mapping, Sequence
from copy import deepcopy
from datetime import datetime, timedelta
from typing import Literal, Protocol, TypeAlias, runtime_checkable

from pydantic import JsonValue

from pydantic_ai._utils import now_utc
from pydantic_ai._uuid import uuid7

__all__ = (
    'HoldsResources',
    'InMemoryResourceLedger',
    'ReleaseFailure',
    'ReleaseOutcome',
    'ReleaseReport',
    'ResourceEntry',
    'ResourceEntryClosedError',
    'ResourceHolderResolver',
    'ResourceKeyConflictError',
    'ResourceLedger',
    'ResourceLedgerError',
    'ResourceOwner',
    'release_owner_resources',
    'sweep_abandoned_resources',
)

ReleaseOutcome: TypeAlias = Literal['released', 'not_found']
"""Result of [`HoldsResources.release`][pydantic_ai_harness.resource_ledger.HoldsResources.release].

- `'released'`: The resource was found on the provider and terminated/removed.
- `'not_found'`: No matching resource exists on the provider (either already gone or a create has not committed yet).
"""

_MAX_OWNER_CLAIM_RETRIES = 8


class ResourceLedgerError(RuntimeError):
    """Raised when a [`ResourceLedger`][pydantic_ai_harness.resource_ledger.ResourceLedger] backend call fails transiently.

    Using a dedicated `RuntimeError` subclass ensures durable workspace operations retry ledger
    outages (including DNS or socket `OSError`s) instead of journaling them as terminal workspace errors.
    """


class ResourceEntryClosedError(Exception):
    """Raised by [`ResourceLedger.attach`][pydantic_ai_harness.resource_ledger.ResourceLedger.attach] or [`open`][pydantic_ai_harness.resource_ledger.ResourceLedger.open] when the entry is closed or already claimed for release.

    A dedicated exception type prevents an unrelated `KeyError` or `IndexError` inside a ledger
    implementation from triggering destructive early-close cleanup.
    """


class ResourceKeyConflictError(ValueError):
    """Raised by [`ResourceLedger.open`][pydantic_ai_harness.resource_ledger.ResourceLedger.open] when `key` is already open for a different `(provider, owner)`."""


@dataclasses.dataclass(frozen=True)
class ResourceOwner:
    """Identifies what owns a tracked external resource so an application can group and release entries.

    `ResourceOwner` groups entries for lifecycle management; it does not enforce authorization.
    Because `conversation_id` may originate from a client, multi-tenant applications should pass
    a custom `resource_owner` or scope their `ResourceLedger` from `ctx.deps`.
    """

    kind: str
    """The scope kind, such as `'conversation'`, `'run'`, or an application-defined kind."""

    id: str
    """The owner's identifier within `kind`."""

    def __post_init__(self) -> None:
        if not self.kind or not isinstance(self.kind, str):
            raise ValueError(f'ResourceOwner.kind must be a non-empty string, got {self.kind!r}.')
        if not self.id or not isinstance(self.id, str):
            raise ValueError(f'ResourceOwner.id must be a non-empty string, got {self.id!r}.')


@dataclasses.dataclass(frozen=True, kw_only=True)
class ResourceEntry:
    """One open external resource recorded in a [`ResourceLedger`][pydantic_ai_harness.resource_ledger.ResourceLedger]."""

    key: str
    """Unique ledger key for this resource allocation (typically the provider create name)."""

    provider: str
    """Provider name identifying which [`HoldsResources`][pydantic_ai_harness.resource_ledger.HoldsResources] can release this entry (e.g. `'modal'`, `'docker'`), matching `WorkspaceRef.provider`."""

    owner: ResourceOwner
    """The owner this resource is grouped under."""

    data: JsonValue
    """Provider-specific JSON data needed to release the resource; must never contain credentials."""

    opened_at: datetime
    """Timezone-aware UTC timestamp when this entry was opened (or last refreshed by a retry `open`)."""

    attached: bool = False
    """Whether creation completed and confirmed data has been attached.

    When `False`, the provider create call may still be in flight, may have failed before creating
    anything, or may have succeeded before the process crashed.
    """

    attached_at: datetime | None = None
    """Timezone-aware UTC timestamp when this entry was attached, or `None` while unattached."""

    resource_id: str | None = None
    """Optional provider-assigned resource identifier (matching `WorkspaceRef.id`, such as a Modal sandbox ID or Docker container name), enabling O(1) lookup via [`ResourceLedger.find_by_resource_id`][pydantic_ai_harness.resource_ledger.ResourceLedger.find_by_resource_id]."""

    releasing: bool = False
    """Whether this entry has been atomically claimed for release via [`claim_for_release`][pydantic_ai_harness.resource_ledger.ResourceLedger.claim_for_release].

    Once `True`, any late `attach` or retry `open` fails with `ResourceEntryClosedError` so a
    concurrently finishing create cannot orphan a live resource after owner deletion or a sweep.
    """

    revision: str = dataclasses.field(default_factory=lambda: str(uuid7()))
    """Opaque token that changes on every `open`, `attach`, and `claim_for_release`.

    Passed as `expected_revision` to [`claim_for_release`][pydantic_ai_harness.resource_ledger.ResourceLedger.claim_for_release]
    and [`close`][pydantic_ai_harness.resource_ledger.ResourceLedger.close] so a sweeper operating on a stale
    snapshot cannot release or close an entry that was concurrently attached or retried.
    """

    def __post_init__(self) -> None:
        if not self.key:
            raise ValueError('ResourceEntry.key must be non-empty.')
        if not self.provider:
            raise ValueError('ResourceEntry.provider must be non-empty.')
        if not self.revision:
            raise ValueError('ResourceEntry.revision must be non-empty.')
        if self.opened_at.tzinfo is None or self.opened_at.utcoffset() is None:
            raise ValueError(f'ResourceEntry.opened_at must be timezone-aware, got {self.opened_at!r}.')
        if self.attached_at is not None and (self.attached_at.tzinfo is None or self.attached_at.utcoffset() is None):
            raise ValueError(f'ResourceEntry.attached_at must be timezone-aware, got {self.attached_at!r}.')
        if self.resource_id is not None and not self.resource_id:
            raise ValueError('ResourceEntry.resource_id must be a non-empty string or None.')


class ResourceLedger(ABC):
    """Durable record of external resources allocated by capabilities.

    Applications subclass this to persist entries (for example in Postgres or Redis) so that
    sandboxes or containers survive crashes and can be released when their owner is deleted or
    when an unattached create is abandoned.
    """

    @abstractmethod
    async def open(self, key: str, *, provider: str, owner: ResourceOwner, data: JsonValue) -> None:
        """Persist a resource entry before the provider create request is sent.

        Implementations must make the entry durable before returning.

        - If `key` is not open, creates a new unattached entry (`releasing=False`, `attached_at=None`,
          `resource_id=None`) with `data`, current UTC `opened_at`, and a fresh `revision`.
        - If `key` is already open with `releasing=True`, raises
          [`ResourceEntryClosedError`][pydantic_ai_harness.resource_ledger.ResourceEntryClosedError]
          so a retry cannot reuse an entry whose owner was deleted or claimed by a sweeper.
        - If `key` is already open with the same `provider` and `owner` and `releasing=False`
          (a retry reusing the same create name), marks `attached=False`, clears `attached_at=None`
          and `resource_id=None` (so `destroy(old_ref)` cannot close the entry covering a new
          create), refreshes `opened_at`, bumps `revision`, and merges `data` with any existing
          dict data (keeping previously recorded fields not overwritten by the retry, such as a
          prior `sandbox_id`).
        - If `key` is already open with a different `provider` or `owner`, raises
          [`ResourceKeyConflictError`][pydantic_ai_harness.resource_ledger.ResourceKeyConflictError].
        """
        raise NotImplementedError

    @abstractmethod
    async def attach(self, key: str, data: JsonValue, *, resource_id: str | None = None) -> None:
        """Update an open, non-releasing entry with confirmed provider data, mark it attached, record `attached_at`, and bump `revision`.

        Repeatable with the same or updated data. When `resource_id` is supplied, stores it on the
        entry so [`find_by_resource_id`][pydantic_ai_harness.resource_ledger.ResourceLedger.find_by_resource_id]
        can locate the entry by provider ID without scanning.

        Raises:
            ResourceEntryClosedError: If `key` is not currently open or has already been claimed
                for release (`releasing=True`).
        """
        raise NotImplementedError

    @abstractmethod
    async def claim_for_release(self, key: str, *, expected_revision: str) -> str | None:
        """Atomically mark `key` as `releasing=True` and bump its `revision` iff its current `revision` matches `expected_revision`.

        Must be called before invoking [`HoldsResources.release`][pydantic_ai_harness.resource_ledger.HoldsResources.release]
        so a concurrent `open` or `attach` cannot race with destructive cleanup.

        Returns:
            The new `revision` string if the claim succeeded, or `None` if `key` is absent or its
            current `revision` did not match `expected_revision`.
        """
        raise NotImplementedError

    @abstractmethod
    async def close(self, key: str, *, expected_revision: str | None = None) -> bool:
        """Mark an entry closed so it no longer appears in [`entries`][pydantic_ai_harness.resource_ledger.ResourceLedger.entries].

        When `expected_revision` is given, closes the entry *only* if its current `revision` matches;
        if the entry was updated concurrently, leaves it open and returns `False`.

        Returns:
            `True` if the entry was closed, `False` if it was absent or had a different `revision`.
        """
        raise NotImplementedError

    @abstractmethod
    async def get(self, key: str) -> ResourceEntry | None:
        """Return the open entry for `key`, or `None` if `key` is not open."""
        raise NotImplementedError

    @abstractmethod
    async def entries(self, *, owner: ResourceOwner | None = None) -> Sequence[ResourceEntry]:
        """Return currently open entries, oldest first (`opened_at` ascending).

        Args:
            owner: When provided, return only entries whose `owner` equals this value.
        """
        raise NotImplementedError

    async def find_by_resource_id(self, *, provider: str, resource_id: str) -> ResourceEntry | None:
        """Return the open entry matching `(provider, resource_id)`, or `None`.

        The default implementation scans [`entries`][pydantic_ai_harness.resource_ledger.ResourceLedger.entries];
        database-backed subclasses should override this with an indexed lookup on `(provider, resource_id)`.
        """
        for entry in await self.entries():
            if entry.provider == provider and entry.resource_id == resource_id:
                return entry
        return None


@runtime_checkable
class HoldsResources(Protocol):
    """Protocol for capabilities or providers that can release resources recorded in a `ResourceLedger`."""

    @property
    def provider(self) -> str:
        """Provider name matching [`ResourceEntry.provider`][pydantic_ai_harness.resource_ledger.ResourceEntry.provider]."""
        ...

    async def release(self, entry: ResourceEntry) -> ReleaseOutcome:
        """Release the resource described by `entry`.

        Implementations must validate `entry.provider == self.provider`, verify they are targeting
        the matching provider account/daemon so a misconfigured sweeper never mistakes an unreachable
        target for a missing resource, and return `'released'` when a resource was terminated/removed
        or `'not_found'` when no such resource exists on the provider. Any mismatch, authentication
        failure, or transient error must raise so the caller does not close the ledger entry.
        """
        ...


@dataclasses.dataclass(frozen=True, kw_only=True)
class ReleaseFailure:
    """One entry whose release, claim, or close operation raised an error."""

    key: str
    provider: str
    error: Exception


@dataclasses.dataclass(frozen=True, kw_only=True)
class ReleaseReport:
    """Outcome of [`release_owner_resources`][pydantic_ai_harness.resource_ledger.release_owner_resources] or [`sweep_abandoned_resources`][pydantic_ai_harness.resource_ledger.sweep_abandoned_resources]."""

    released: tuple[str, ...] = ()
    """Keys whose provider confirmed termination/removal and that were closed."""

    expired: tuple[str, ...] = ()
    """Keys that returned `'not_found'` (already gone or past `min_unattached_age`) and were closed."""

    pending: tuple[str, ...] = ()
    """Unattached keys younger than `min_unattached_age` left open until the grace period elapses (in owner deletion, already claimed with `releasing=True` so late attaches are rejected)."""

    contended: tuple[str, ...] = ()
    """Keys skipped because another worker concurrently updated their `revision` before claim or close."""

    skipped: tuple[str, ...] = ()
    """Keys whose `entry.provider` had no matching holder in `holders`; left open (and claimed in owner deletion)."""

    failed: tuple[ReleaseFailure, ...] = ()
    """Entries whose claim, release, or close raised an error; left open while the remaining entries continued."""


ResourceHolderResolver: TypeAlias = Callable[[ResourceEntry], HoldsResources | None | Awaitable[HoldsResources | None]]
"""Per-entry resolver returning the [`HoldsResources`][pydantic_ai_harness.resource_ledger.HoldsResources] able to release `entry` (for example with per-tenant credentials), or `None` to skip it."""

_HoldersInput: TypeAlias = Mapping[str, HoldsResources] | Sequence[HoldsResources] | ResourceHolderResolver


def _index_holders(holders: Mapping[str, HoldsResources] | Sequence[HoldsResources]) -> dict[str, HoldsResources]:
    if isinstance(holders, Mapping):
        return dict(holders)
    by_provider: dict[str, HoldsResources] = {}
    for holder in holders:
        if holder.provider in by_provider:
            raise ValueError(f'Duplicate resource holder for provider {holder.provider!r}.')
        by_provider[holder.provider] = holder
    return by_provider


def _holder_lookup(
    holders: _HoldersInput,
) -> Callable[[ResourceEntry], Awaitable[HoldsResources | None]]:
    if callable(holders):

        async def resolve_callable(entry: ResourceEntry) -> HoldsResources | None:
            raw = holders(entry)
            return await raw if inspect.isawaitable(raw) else raw

        return resolve_callable

    by_provider = _index_holders(holders)

    async def resolve_indexed(entry: ResourceEntry) -> HoldsResources | None:
        return by_provider.get(entry.provider)

    return resolve_indexed


async def _call_is_adopted(
    is_adopted: Callable[[ResourceEntry], bool | Awaitable[bool]],
    entry: ResourceEntry,
) -> bool:
    raw = is_adopted(entry)
    result = await raw if inspect.isawaitable(raw) else raw
    if type(result) is not bool:
        raise TypeError(f'`is_adopted` must return a bool, got {type(result).__name__}.')
    return result


def _empty_str_list() -> list[str]:
    return []


def _empty_failure_list() -> list[ReleaseFailure]:
    return []


@dataclasses.dataclass
class _ReportBuilder:
    released: list[str] = dataclasses.field(default_factory=_empty_str_list)
    expired: list[str] = dataclasses.field(default_factory=_empty_str_list)
    pending: list[str] = dataclasses.field(default_factory=_empty_str_list)
    contended: list[str] = dataclasses.field(default_factory=_empty_str_list)
    skipped: list[str] = dataclasses.field(default_factory=_empty_str_list)
    failed: list[ReleaseFailure] = dataclasses.field(default_factory=_empty_failure_list)

    def build(self) -> ReleaseReport:
        return ReleaseReport(
            released=tuple(self.released),
            expired=tuple(self.expired),
            pending=tuple(self.pending),
            contended=tuple(self.contended),
            skipped=tuple(self.skipped),
            failed=tuple(self.failed),
        )


def _checked_now(now: Callable[[], datetime]) -> datetime:
    current = now()
    if current.tzinfo is None or current.utcoffset() is None:
        raise ValueError(f'`now()` must return a timezone-aware datetime, got {current!r}.')
    return current


async def _claim_with_retry(
    ledger: ResourceLedger,
    entry: ResourceEntry,
) -> tuple[ResourceEntry, str] | None:
    """Claim an owner's entry for release, re-reading on revision mismatch so a mid-call attach cannot escape."""
    current = entry
    for _ in range(_MAX_OWNER_CLAIM_RETRIES):
        claimed_rev = await ledger.claim_for_release(current.key, expected_revision=current.revision)
        if claimed_rev is not None:
            return current, claimed_rev
        refreshed = await ledger.get(current.key)
        if refreshed is None:
            return None
        current = refreshed
    return None


async def _claim_owner_entries(
    ledger: ResourceLedger,
    owner: ResourceOwner,
    report: _ReportBuilder,
) -> list[tuple[ResourceEntry, str]]:
    """Claim every open entry for `owner` up front so slow provider releases cannot race mid-call attaches."""
    claimed: list[tuple[ResourceEntry, str]] = []
    for entry in await ledger.entries(owner=owner):
        try:
            result = await _claim_with_retry(ledger, entry)
        except Exception as error:
            report.failed.append(ReleaseFailure(key=entry.key, provider=entry.provider, error=error))
            continue
        if result is None:
            try:
                still_open = await ledger.get(entry.key) is not None
            except Exception as error:
                report.failed.append(ReleaseFailure(key=entry.key, provider=entry.provider, error=error))
                continue
            if still_open:
                report.contended.append(entry.key)
            continue
        claimed.append(result)
    return claimed


async def _release_and_close_claimed(
    ledger: ResourceLedger,
    holder: HoldsResources,
    entry: ResourceEntry,
    claimed_revision: str,
    report: _ReportBuilder,
) -> None:
    try:
        outcome = await holder.release(entry)
    except Exception as error:
        report.failed.append(ReleaseFailure(key=entry.key, provider=entry.provider, error=error))
        return
    try:
        closed = await ledger.close(entry.key, expected_revision=claimed_revision)
    except Exception as error:
        report.failed.append(ReleaseFailure(key=entry.key, provider=entry.provider, error=error))
        return
    if not closed:
        report.contended.append(entry.key)
    elif outcome == 'released':
        report.released.append(entry.key)
    else:
        report.expired.append(entry.key)


async def _resolve_holder_for_entry(
    resolve_holder: Callable[[ResourceEntry], Awaitable[HoldsResources | None]],
    entry: ResourceEntry,
    report: _ReportBuilder,
) -> HoldsResources | None:
    try:
        holder = await resolve_holder(entry)
    except Exception as error:
        report.failed.append(ReleaseFailure(key=entry.key, provider=entry.provider, error=error))
        return None
    if holder is None:
        report.skipped.append(entry.key)
        return None
    return holder


async def release_owner_resources(
    ledger: ResourceLedger,
    holders: _HoldersInput,
    *,
    owner: ResourceOwner,
    min_unattached_age: timedelta = timedelta(hours=1),
    now: Callable[[], datetime] = now_utc,
) -> ReleaseReport:
    """Release and close all open entries belonging to `owner` (for example on conversation deletion).

    Claims every entry of `owner` *before* running slow provider `release()` calls, retrying on
    revision mismatch so a create that attaches concurrently is still claimed and released:

    - `holders` may be a mapping/sequence of `HoldsResources` (one per provider) or a sync/async
      [`ResourceHolderResolver`][pydantic_ai_harness.resource_ledger.ResourceHolderResolver] taking
      each `ResourceEntry` (for multi-tenant credentials).
    - Unattached entries younger than `min_unattached_age` are claimed (`releasing=True`) and left
      in `pending` without calling `holders` or `release()`: any late `attach` is rejected and
      cleaned up, and `sweep_abandoned_resources` cleans up the entry after `min_unattached_age` if
      the worker crashed.
    - Entries without a matching holder in `holders` are still claimed (`releasing=True`) so an
      in-flight create cannot attach, then reported in `skipped`.
    - All other claimed entries (attached entries and aged unattached entries) are released and
      compare-and-closed.
    - Per-entry errors (including holder resolver failures) are collected in `report.failed` without
      aborting remaining entries.
    """
    if min_unattached_age < timedelta(0):
        raise ValueError(f'min_unattached_age must be non-negative, got {min_unattached_age!r}.')
    resolve_holder = _holder_lookup(holders)
    report = _ReportBuilder()

    # Phase 1: Claim all entries belonging to `owner` up front (re-reading on revision mismatch).
    claimed = await _claim_owner_entries(ledger, owner, report)

    # Phase 2: Release and close all claimed entries that are eligible and have a holder.
    for entry, claimed_revision in claimed:
        if not entry.attached and _checked_now(now) - entry.opened_at < min_unattached_age:
            report.pending.append(entry.key)
            continue
        holder = await _resolve_holder_for_entry(resolve_holder, entry, report)
        if holder is None:
            continue
        await _release_and_close_claimed(ledger, holder, entry, claimed_revision, report)

    return report.build()


async def _check_adoption(
    entry: ResourceEntry,
    is_adopted: Callable[[ResourceEntry], bool | Awaitable[bool]],
    report: _ReportBuilder,
) -> bool | None:
    """Return `True` if adopted, `False` if unadopted, or `None` if `is_adopted` failed (recorded in `report.failed`)."""
    try:
        return await _call_is_adopted(is_adopted, entry)
    except Exception as error:
        report.failed.append(ReleaseFailure(key=entry.key, provider=entry.provider, error=error))
        return None


async def _ready_to_sweep(
    entry: ResourceEntry,
    *,
    min_unattached_age: timedelta,
    is_adopted: Callable[[ResourceEntry], bool | Awaitable[bool]] | None,
    min_unadopted_age: timedelta | None,
    now: Callable[[], datetime],
    report: _ReportBuilder,
) -> bool:
    """Return whether `entry` is past its grace period and eligible to resolve a holder and claim."""
    if entry.attached and not entry.releasing:
        if is_adopted is None:
            return False
        assert min_unadopted_age is not None
        attached_since = entry.attached_at if entry.attached_at is not None else entry.opened_at
        if _checked_now(now) - attached_since < min_unadopted_age:
            report.pending.append(entry.key)
            return False
        return await _check_adoption(entry, is_adopted, report) is False
    if not entry.attached and _checked_now(now) - entry.opened_at < min_unattached_age:
        report.pending.append(entry.key)
        return False
    return True


async def _sweep_one_entry(
    ledger: ResourceLedger,
    entry: ResourceEntry,
    *,
    resolve_holder: Callable[[ResourceEntry], Awaitable[HoldsResources | None]],
    min_unattached_age: timedelta,
    is_adopted: Callable[[ResourceEntry], bool | Awaitable[bool]] | None,
    min_unadopted_age: timedelta | None,
    now: Callable[[], datetime],
    report: _ReportBuilder,
) -> None:
    if not await _ready_to_sweep(
        entry,
        min_unattached_age=min_unattached_age,
        is_adopted=is_adopted,
        min_unadopted_age=min_unadopted_age,
        now=now,
        report=report,
    ):
        return
    holder = await _resolve_holder_for_entry(resolve_holder, entry, report)
    if holder is None:
        return
    if entry.attached and not entry.releasing:
        assert is_adopted is not None
        # Re-check immediately before claiming so an adoption that finished during a slow holder lookup is not killed.
        if await _check_adoption(entry, is_adopted, report) is not False:
            return
    try:
        claimed_revision = await ledger.claim_for_release(entry.key, expected_revision=entry.revision)
    except Exception as error:
        report.failed.append(ReleaseFailure(key=entry.key, provider=entry.provider, error=error))
        return
    if claimed_revision is None:
        report.contended.append(entry.key)
        return
    await _release_and_close_claimed(ledger, holder, entry, claimed_revision, report)


async def sweep_abandoned_resources(
    ledger: ResourceLedger,
    holders: _HoldersInput,
    *,
    min_unattached_age: timedelta = timedelta(hours=1),
    is_adopted: Callable[[ResourceEntry], bool | Awaitable[bool]] | None = None,
    min_unadopted_age: timedelta | None = None,
    now: Callable[[], datetime] = now_utc,
) -> ReleaseReport:
    """Periodic sweeper for abandoned unattached entries, previously claimed releases, and optional unadopted orphans.

    - Without `is_adopted`, never touches live attached resources (`entry.attached and not entry.releasing`).
    - With `is_adopted`, `min_unadopted_age` is required and must exceed the longest time a resource can
      remain attached before the host adopts it (for example, longer than your maximum run duration if you
      save `result.workspace.ref` at run end). Entries younger than `min_unadopted_age` land in `pending`;
      older entries are checked with `is_adopted` (which must return a `bool`) before resolving `holders`
      and re-checked immediately before claiming. Because adoption lives outside the ledger, a narrow
      TOCTOU window still exists between the second `is_adopted` check and `claim_for_release` unless
      adoption updates or closes the ledger entry.
    - Never calls `holders` or `release()` on unattached entries younger than `min_unattached_age` (default
      1 hour, well above provider create timeouts such as Modal's 600-second create limit).
    - `holders` may be a mapping/sequence of `HoldsResources` or a sync/async
      [`ResourceHolderResolver`][pydantic_ai_harness.resource_ledger.ResourceHolderResolver] taking
      each `ResourceEntry` (for multi-tenant credentials).
    - Atomically claims each entry via `claim_for_release` before calling `holder.release(entry)` so an
      entry that concurrently attaches or retries is reported in `contended` and never killed.
    - Collects per-entry errors in `report.failed` so one unreachable target cannot stall the sweep.
    """
    if min_unattached_age < timedelta(0):
        raise ValueError(f'min_unattached_age must be non-negative, got {min_unattached_age!r}.')
    if is_adopted is not None and min_unadopted_age is None:
        raise ValueError('`min_unadopted_age` must be provided when `is_adopted` is set.')
    if min_unadopted_age is not None and min_unadopted_age < timedelta(0):
        raise ValueError(f'min_unadopted_age must be non-negative, got {min_unadopted_age!r}.')
    resolve_holder = _holder_lookup(holders)
    report = _ReportBuilder()

    for entry in await ledger.entries():
        await _sweep_one_entry(
            ledger,
            entry,
            resolve_holder=resolve_holder,
            min_unattached_age=min_unattached_age,
            is_adopted=is_adopted,
            min_unadopted_age=min_unadopted_age,
            now=now,
            report=report,
        )

    return report.build()


class InMemoryResourceLedger(ResourceLedger):
    """In-memory [`ResourceLedger`][pydantic_ai_harness.resource_ledger.ResourceLedger] for tests and single-process scripts.

    Entries live only in process memory and are lost on a crash, so production deployments should
    back `ResourceLedger` with durable storage.
    """

    def __init__(self, *, clock: Callable[[], datetime] = now_utc) -> None:
        self._clock = clock
        self._entries: dict[str, ResourceEntry] = {}

    async def open(self, key: str, *, provider: str, owner: ResourceOwner, data: JsonValue) -> None:
        existing = self._entries.get(key)
        if existing is not None:
            if existing.provider != provider or existing.owner != owner:
                raise ResourceKeyConflictError(
                    f'Resource ledger key {key!r} is already open for '
                    f'({existing.provider!r}, {existing.owner!r}), not ({provider!r}, {owner!r}).'
                )
            if existing.releasing:
                raise ResourceEntryClosedError(f'Resource ledger entry {key!r} has been claimed for release.')
            # Merge dict payloads so retry updates (e.g. changed app/environment) are recorded while
            # keeping any prior attached identifier (such as `sandbox_id`) until the retry attaches.
            merged_data: JsonValue
            if isinstance(existing.data, dict) and isinstance(data, dict):
                merged_data = {**deepcopy(existing.data), **deepcopy(data)}
            else:
                merged_data = deepcopy(data)
            self._entries[key] = dataclasses.replace(
                existing,
                data=merged_data,
                opened_at=self._clock(),
                attached=False,
                attached_at=None,
                resource_id=None,
                revision=str(uuid7()),
            )
            return
        self._entries[key] = ResourceEntry(
            key=key,
            provider=provider,
            owner=owner,
            data=deepcopy(data),
            opened_at=self._clock(),
            attached=False,
            attached_at=None,
            resource_id=None,
            releasing=False,
            revision=str(uuid7()),
        )

    async def attach(self, key: str, data: JsonValue, *, resource_id: str | None = None) -> None:
        existing = self._entries.get(key)
        if existing is None or existing.releasing:
            raise ResourceEntryClosedError(f'Resource ledger entry {key!r} is not open for attachment.')
        if resource_id is not None and not resource_id:
            raise ValueError('ResourceEntry.resource_id must be a non-empty string or None.')
        self._entries[key] = dataclasses.replace(
            existing,
            data=deepcopy(data),
            attached=True,
            attached_at=self._clock(),
            resource_id=resource_id if resource_id is not None else existing.resource_id,
            revision=str(uuid7()),
        )

    async def claim_for_release(self, key: str, *, expected_revision: str) -> str | None:
        existing = self._entries.get(key)
        if existing is None or existing.revision != expected_revision:
            return None
        new_revision = str(uuid7())
        self._entries[key] = dataclasses.replace(existing, releasing=True, revision=new_revision)
        return new_revision

    async def close(self, key: str, *, expected_revision: str | None = None) -> bool:
        existing = self._entries.get(key)
        if existing is None:
            return False
        if expected_revision is not None and existing.revision != expected_revision:
            return False
        del self._entries[key]
        return True

    async def get(self, key: str) -> ResourceEntry | None:
        entry = self._entries.get(key)
        if entry is None:
            return None
        return dataclasses.replace(entry, data=deepcopy(entry.data))

    async def entries(self, *, owner: ResourceOwner | None = None) -> Sequence[ResourceEntry]:
        matching = (entry for entry in self._entries.values() if owner is None or entry.owner == owner)
        ordered = sorted(matching, key=lambda entry: entry.opened_at)
        return tuple(dataclasses.replace(entry, data=deepcopy(entry.data)) for entry in ordered)
