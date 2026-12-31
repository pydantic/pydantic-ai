"""Tests for `pydantic_ai_harness.resource_ledger`."""

from __future__ import annotations

import asyncio
from datetime import UTC, datetime, timedelta

import pytest
from pydantic import JsonValue

from pydantic_ai_harness.resource_ledger import (
    HoldsResources,
    InMemoryResourceLedger,
    ReleaseOutcome,
    ReleaseReport,
    ResourceEntry,
    ResourceEntryClosedError,
    ResourceKeyConflictError,
    ResourceLedger,
    ResourceOwner,
    release_owner_resources,
    sweep_abandoned_resources,
)


async def test_open_retry_attach_compare_close_and_reopen() -> None:
    t0 = datetime(2026, 1, 1, tzinfo=UTC)
    t_attach = t0 + timedelta(minutes=1)
    ticks = iter([t0, t_attach, t0 + timedelta(hours=2), t0 + timedelta(hours=3)])
    ledger = InMemoryResourceLedger(clock=lambda: next(ticks))
    owner = ResourceOwner('conversation', 'conv-1')

    await ledger.open('sb-1', provider='modal', owner=owner, data={'app_name': 'app', 'name': 'sb-1'})
    [entry] = await ledger.entries()
    assert entry.key == 'sb-1'
    assert entry.provider == 'modal'
    assert entry.owner == owner
    assert entry.data == {'app_name': 'app', 'name': 'sb-1'}
    assert entry.opened_at == t0
    assert entry.attached is False
    assert entry.attached_at is None
    assert entry.resource_id is None
    rev1 = entry.revision

    await ledger.attach('sb-1', {'app_name': 'app', 'name': 'sb-1', 'sandbox_id': 'id-1'}, resource_id='id-1')
    [attached] = await ledger.entries()
    assert attached.attached is True
    assert attached.opened_at == t0
    assert attached.attached_at == t_attach
    assert attached.resource_id == 'id-1'
    assert attached.data == {'app_name': 'app', 'name': 'sb-1', 'sandbox_id': 'id-1'}
    assert attached.revision != rev1
    assert await ledger.find_by_resource_id(provider='modal', resource_id='id-1') == attached
    assert await ledger.find_by_resource_id(provider='docker', resource_id='id-1') is None
    assert await ledger.find_by_resource_id(provider='modal', resource_id='missing') is None
    rev2 = attached.revision

    # Retrying `open` with the same (provider, owner) refreshes `opened_at`, marks `attached=False`,
    # clears `attached_at` and `resource_id` (so `destroy(old_ref)` cannot close the retried entry),
    # bumps `revision`, and merges new data while preserving previously attached `sandbox_id`.
    await ledger.open(
        'sb-1', provider='modal', owner=owner, data={'app_name': 'app-v2', 'name': 'sb-1', 'environment': 'prod'}
    )
    [retried] = await ledger.entries()
    assert retried.attached is False
    assert retried.attached_at is None
    assert retried.resource_id is None
    assert await ledger.find_by_resource_id(provider='modal', resource_id='id-1') is None
    assert retried.opened_at == t0 + timedelta(hours=2)
    assert retried.data == {'app_name': 'app-v2', 'name': 'sb-1', 'environment': 'prod', 'sandbox_id': 'id-1'}
    assert retried.revision != rev2
    rev3 = retried.revision

    # Key collision with a different owner or provider raises `ResourceKeyConflictError`.
    with pytest.raises(ResourceKeyConflictError, match='already open'):
        await ledger.open('sb-1', provider='modal', owner=ResourceOwner('run', 'other'), data={'name': 'sb-1'})
    with pytest.raises(ResourceKeyConflictError, match='already open'):
        await ledger.open('sb-1', provider='docker', owner=owner, data={'name': 'sb-1'})

    # Compare-and-close with a stale revision refuses to close!
    assert await ledger.close('sb-1', expected_revision=rev1) is False
    assert await ledger.close('sb-1', expected_revision=rev2) is False
    assert len(await ledger.entries()) == 1

    # Compare-and-close with the current revision closes and returns True; repeating returns False.
    assert await ledger.close('sb-1', expected_revision=rev3) is True
    assert await ledger.close('sb-1', expected_revision=rev3) is False
    assert await ledger.close('never-existed') is False
    assert await ledger.entries() == ()

    # Reopening after `close` opens a fresh unattached entry with a new `opened_at`.
    await ledger.open('sb-1', provider='modal', owner=owner, data={'name': 'sb-1'})
    [reopened] = await ledger.entries()
    assert reopened.attached is False
    assert reopened.opened_at == t0 + timedelta(hours=3)
    assert reopened.data == {'name': 'sb-1'}


async def test_attach_unknown_or_closed_key_raises_entry_closed_error() -> None:
    ledger = InMemoryResourceLedger()
    with pytest.raises(ResourceEntryClosedError):
        await ledger.attach('missing', {'id': 'x'})

    owner = ResourceOwner('run', 'r-1')
    await ledger.open('k-1', provider='docker', owner=owner, data={'name': 'k-1'})
    await ledger.close('k-1')
    with pytest.raises(ResourceEntryClosedError):
        await ledger.attach('k-1', {'name': 'k-1'})


async def test_entries_ordered_oldest_first_and_filtered_by_owner() -> None:
    base = datetime(2026, 1, 1, tzinfo=UTC)
    times = iter(
        [
            base + timedelta(seconds=30),
            base + timedelta(seconds=10),
            base + timedelta(seconds=10),
            base + timedelta(seconds=20),
        ]
    )
    ledger = InMemoryResourceLedger(clock=lambda: next(times))
    owner_a = ResourceOwner('conversation', 'a')
    owner_b = ResourceOwner('conversation', 'b')

    await ledger.open('third', provider='modal', owner=owner_a, data={'name': 'third'})
    await ledger.open('first-a', provider='modal', owner=owner_a, data={'name': 'first-a'})
    await ledger.open('first-b', provider='docker', owner=owner_b, data={'name': 'first-b'})
    await ledger.open('second', provider='docker', owner=owner_b, data={'name': 'second'})

    assert [e.key for e in await ledger.entries()] == ['first-a', 'first-b', 'second', 'third']
    assert [e.key for e in await ledger.entries(owner=owner_a)] == ['first-a', 'third']
    assert [e.key for e in await ledger.entries(owner=owner_b)] == ['first-b', 'second']
    assert await ledger.entries(owner=ResourceOwner('tenant', 'none')) == ()


async def test_in_memory_ledger_isolates_mutated_data() -> None:
    ledger = InMemoryResourceLedger()
    owner = ResourceOwner('conversation', 'c-1')
    payload: dict[str, JsonValue] = {'name': 'c-1', 'nested': ['a']}
    await ledger.open('k', provider='docker', owner=owner, data=payload)
    payload['name'] = 'mutated'

    [entry] = await ledger.entries()
    assert entry.data == {'name': 'c-1', 'nested': ['a']}
    assert isinstance(entry.data, dict)
    entry.data['name'] = 'mutated-again'
    [fresh] = await ledger.entries()
    assert fresh.data == {'name': 'c-1', 'nested': ['a']}


async def test_validation_and_protocol_precision() -> None:
    class _Holder:
        @property
        def provider(self) -> str:
            return 'custom'

        async def release(self, entry: ResourceEntry) -> ReleaseOutcome:
            del entry
            return 'released'

    holder = _Holder()
    assert isinstance(holder, HoldsResources)
    assert holder.provider == 'custom'
    sample_entry = ResourceEntry(
        key='k',
        provider='custom',
        owner=ResourceOwner('conversation', 'c'),
        data={},
        opened_at=datetime(2026, 1, 1, tzinfo=UTC),
    )
    assert await holder.release(sample_entry) == 'released'
    assert not isinstance(asyncio.Lock(), HoldsResources)
    assert isinstance(InMemoryResourceLedger(), ResourceLedger)

    with pytest.raises(ValueError, match='kind'):
        ResourceOwner('', 'id-1')
    with pytest.raises(ValueError, match='id'):
        ResourceOwner('conversation', '')
    with pytest.raises(ValueError, match='key'):
        ResourceEntry(
            key='',
            provider='modal',
            owner=ResourceOwner('conversation', 'c'),
            data={},
            opened_at=datetime(2026, 1, 1, tzinfo=UTC),
        )
    with pytest.raises(ValueError, match='provider'):
        ResourceEntry(
            key='k',
            provider='',
            owner=ResourceOwner('conversation', 'c'),
            data={},
            opened_at=datetime(2026, 1, 1, tzinfo=UTC),
        )
    with pytest.raises(ValueError, match='revision'):
        ResourceEntry(
            key='k',
            provider='modal',
            owner=ResourceOwner('conversation', 'c'),
            data={},
            opened_at=datetime(2026, 1, 1, tzinfo=UTC),
            revision='',
        )
    with pytest.raises(ValueError, match='timezone-aware'):
        ResourceEntry(
            key='k',
            provider='modal',
            owner=ResourceOwner('conversation', 'c'),
            data={},
            opened_at=datetime(2026, 1, 1),
        )
    with pytest.raises(ValueError, match='attached_at'):
        ResourceEntry(
            key='k',
            provider='modal',
            owner=ResourceOwner('conversation', 'c'),
            data={},
            opened_at=datetime(2026, 1, 1, tzinfo=UTC),
            attached_at=datetime(2026, 1, 1),
        )
    with pytest.raises(ValueError, match='resource_id'):
        ResourceEntry(
            key='k',
            provider='modal',
            owner=ResourceOwner('conversation', 'c'),
            data={},
            opened_at=datetime(2026, 1, 1, tzinfo=UTC),
            resource_id='',
        )


async def test_sweep_abandoned_claims_atomically_and_never_kills_concurrently_attached() -> None:
    t0 = datetime(2026, 1, 1, 12, 0, tzinfo=UTC)
    clock_values = iter(
        [
            t0 - timedelta(hours=2),  # attached-live open
            t0 - timedelta(hours=2),  # attached-live attach
            t0 + timedelta(minutes=50),  # unattached-young (10m old -> MUST NOT even call release!)
            t0 - timedelta(hours=2),  # unattached-abandoned (released -> closed; triggers attach on next entry!)
            t0 - timedelta(hours=2),  # unattached-raced (attached while earlier entry was releasing -> NEVER released!)
            t0 - timedelta(hours=2),  # unattached-failed (raises -> collected in failed, sweep continues!)
            t0 - timedelta(hours=2),  # unattached-expired (not_found -> closed in expired)
            t0 - timedelta(hours=2),  # unknown-provider (skipped)
            t0 + timedelta(hours=1),  # unattached-raced attach during release callback
        ]
    )
    ledger = InMemoryResourceLedger(clock=lambda: next(clock_values))
    owner = ResourceOwner('conversation', 'c-1')

    await ledger.open('attached-live', provider='modal', owner=owner, data={})
    await ledger.attach('attached-live', {'sandbox_id': 'sb-live'})
    await ledger.open('unattached-young', provider='modal', owner=owner, data={})
    await ledger.open('unattached-abandoned', provider='modal', owner=owner, data={})
    await ledger.open('unattached-raced', provider='modal', owner=owner, data={})
    await ledger.open('unattached-failed', provider='modal', owner=owner, data={})
    await ledger.open('unattached-expired', provider='modal', owner=owner, data={})
    await ledger.open('unknown-provider', provider='e2b', owner=owner, data={})

    called: list[str] = []

    class _FakeHolder:
        @property
        def provider(self) -> str:
            return 'modal'

        async def release(self, entry: ResourceEntry) -> ReleaseOutcome:
            called.append(entry.key)
            if entry.key == 'unattached-abandoned':
                # While this entry is releasing, `unattached-raced` finishes creating and attaches!
                await ledger.attach('unattached-raced', {'sandbox_id': 'sb-just-born'})
                return 'released'
            if entry.key == 'unattached-failed':
                raise RuntimeError('transient outage')
            return 'not_found'

    now_at = t0 + timedelta(hours=1)
    report = await sweep_abandoned_resources(
        ledger,
        [_FakeHolder()],
        min_unattached_age=timedelta(hours=1),
        now=lambda: now_at,
    )

    # NONE of `attached-live`, `unattached-young`, OR `unattached-raced` had `release()` called!
    assert 'attached-live' not in called
    assert 'unattached-young' not in called
    assert 'unattached-raced' not in called
    assert report.released == ('unattached-abandoned',)
    assert report.expired == ('unattached-expired',)
    assert report.pending == ('unattached-young',)
    assert report.contended == ('unattached-raced',)
    assert report.skipped == ('unknown-provider',)
    assert len(report.failed) == 1
    assert report.failed[0].key == 'unattached-failed'
    assert isinstance(report.failed[0].error, RuntimeError)

    # The concurrently attached entry survived untouched!
    remaining = {e.key: e for e in await ledger.entries()}
    assert 'attached-live' in remaining
    assert 'unattached-raced' in remaining and remaining['unattached-raced'].attached is True
    assert 'unattached-young' in remaining
    assert 'unattached-failed' in remaining
    assert 'unknown-provider' in remaining
    assert 'unattached-abandoned' not in remaining
    assert 'unattached-expired' not in remaining


async def test_release_owner_claims_young_entry_so_late_attach_is_rejected_and_close_errors_collected() -> None:
    t0 = datetime(2026, 1, 1, 12, 0, tzinfo=UTC)
    ledger = InMemoryResourceLedger(clock=lambda: t0)
    owner_a = ResourceOwner('conversation', 'a')
    owner_b = ResourceOwner('conversation', 'b')

    await ledger.open('a-attached', provider='modal', owner=owner_a, data={})
    await ledger.attach('a-attached', {'sandbox_id': 'sb-a'})
    await ledger.open('a-young', provider='modal', owner=owner_a, data={})
    await ledger.open('b-attached', provider='modal', owner=owner_b, data={})
    await ledger.attach('b-attached', {'sandbox_id': 'sb-b'})

    class _Holder:
        @property
        def provider(self) -> str:
            return 'modal'

        async def release(self, entry: ResourceEntry) -> ReleaseOutcome:
            return 'released' if entry.key == 'a-attached' else 'not_found'

    report = await release_owner_resources(
        ledger,
        [_Holder()],
        owner=owner_a,
        min_unattached_age=timedelta(hours=1),
        now=lambda: t0 + timedelta(minutes=5),
    )
    assert report == ReleaseReport(released=('a-attached',), pending=('a-young',))

    # `a-young` was atomically claimed (`releasing=True`), so a late `attach` or retry `open` is rejected!
    [young_entry] = await ledger.entries(owner=owner_a)
    assert young_entry.releasing is True
    with pytest.raises(ResourceEntryClosedError):
        await ledger.attach('a-young', {'sandbox_id': 'sb-late'})
    with pytest.raises(ResourceEntryClosedError):
        await ledger.open('a-young', provider='modal', owner=owner_a, data={})

    # If `ledger.close()` raises, the error is collected in `report.failed` instead of aborting the sweep.
    class _BrokenCloseLedger(InMemoryResourceLedger):
        async def close(self, key: str, *, expected_revision: str | None = None) -> bool:
            del key, expected_revision
            raise RuntimeError('close failed')

    broken = _BrokenCloseLedger(clock=lambda: t0)
    await broken.open('k1', provider='modal', owner=owner_a, data={})
    await broken.attach('k1', {'sandbox_id': 'sb-1'})
    broken_report = await release_owner_resources(broken, [_Holder()], owner=owner_a)
    assert len(broken_report.failed) == 1
    assert broken_report.failed[0].key == 'k1'
    assert isinstance(broken_report.failed[0].error, RuntimeError)

    with pytest.raises(ValueError, match='Duplicate resource holder'):
        await release_owner_resources(ledger, [_Holder(), _Holder()], owner=owner_a)
    with pytest.raises(ValueError, match='non-negative'):
        await release_owner_resources(ledger, [_Holder()], owner=owner_a, min_unattached_age=timedelta(seconds=-1))


async def test_release_owner_claims_mid_call_attach_and_unmatched_provider() -> None:
    """Owner deletion claims all entries up front (retrying CAS if one attaches mid-claim) and claims skipped providers."""
    t0 = datetime(2026, 1, 1, 12, 0, tzinfo=UTC)
    owner = ResourceOwner('conversation', 'conv-race')

    class _AttachOnFirstClaimLedger(InMemoryResourceLedger):
        def __init__(self) -> None:
            super().__init__(clock=lambda: t0)
            self._raced = False

        async def claim_for_release(self, key: str, *, expected_revision: str) -> str | None:
            if key == 'inflight' and not self._raced:
                # Simulate `inflight` finishing creation & attaching right before owner deletion claims it!
                self._raced = True
                await self.attach('inflight', {'sandbox_id': 'sb-just-attached'})
            return await super().claim_for_release(key, expected_revision=expected_revision)

    ledger = _AttachOnFirstClaimLedger()
    await ledger.open('old', provider='modal', owner=owner, data={})
    await ledger.attach('old', {'sandbox_id': 'sb-old'})
    await ledger.open('inflight', provider='modal', owner=owner, data={})
    await ledger.open('other-prov', provider='e2b', owner=owner, data={})
    await ledger.attach('other-prov', {'id': 'e2b-1'})

    released_keys: list[str] = []

    class _Holder:
        @property
        def provider(self) -> str:
            return 'modal'

        async def release(self, entry: ResourceEntry) -> ReleaseOutcome:
            released_keys.append(entry.key)
            return 'released'

    report = await release_owner_resources(
        ledger,
        [_Holder()],
        owner=owner,
        min_unattached_age=timedelta(hours=1),
        now=lambda: t0 + timedelta(minutes=2),
    )
    # BOTH `old` AND `inflight` (which attached mid-claim!) were claimed, released, and closed!
    assert report == ReleaseReport(released=('old', 'inflight'), skipped=('other-prov',))
    assert released_keys == ['old', 'inflight']

    # Even the skipped provider's entry was marked `releasing=True` so a late attach cannot sneak in!
    [remaining] = await ledger.entries(owner=owner)
    assert remaining.key == 'other-prov'
    assert remaining.releasing is True
    assert await ledger.get('other-prov') == remaining
    assert await ledger.get('nonexistent') is None
    with pytest.raises(ResourceEntryClosedError):
        await ledger.attach('other-prov', {'id': 'late'})

    # Exhausted claim retries land in `contended`, and a `get()` failure during fallback lands in `failed`.
    class _AlwaysContendedLedger(InMemoryResourceLedger):
        async def claim_for_release(self, key: str, *, expected_revision: str) -> str | None:
            del key, expected_revision
            return None

    contended_ledger = _AlwaysContendedLedger(clock=lambda: t0)
    await contended_ledger.open('stuck', provider='modal', owner=owner, data={})
    contended_report = await release_owner_resources(contended_ledger, [_Holder()], owner=owner)
    assert contended_report == ReleaseReport(contended=('stuck',))

    class _FailingGetLedger(_AlwaysContendedLedger):
        async def get(self, key: str) -> ResourceEntry | None:
            del key
            raise RuntimeError('get boom')

    failing_get = _FailingGetLedger(clock=lambda: t0)
    await failing_get.open('stuck', provider='modal', owner=owner, data={})
    fail_report = await release_owner_resources(failing_get, [_Holder()], owner=owner)
    assert len(fail_report.failed) == 1 and isinstance(fail_report.failed[0].error, RuntimeError)


async def test_sweep_is_adopted_and_callable_holder_resolver_for_multi_tenant() -> None:
    t0 = datetime(2026, 1, 1, 12, 0, tzinfo=UTC)
    now = [t0]
    ledger = InMemoryResourceLedger(clock=lambda: now[0])
    owner_a = ResourceOwner('tenant', 'a')
    owner_b = ResourceOwner('tenant', 'b')

    # Empty resource_id on attach is rejected.
    await ledger.open('young-attached', provider='modal', owner=owner_a, data={})
    with pytest.raises(ValueError, match='resource_id'):
        await ledger.attach('young-attached', {}, resource_id='')

    # 1. Old attached entry that IS adopted -> skipped without ever calling holder resolver.
    await ledger.open('adopted-live', provider='modal', owner=owner_a, data={})
    await ledger.attach('adopted-live', {'sandbox_id': 'sb-adopted'}, resource_id='sb-adopted')
    # 2. Old attached entry that is NOT adopted (crashed between attach and host DB write) -> swept!
    await ledger.open('unadopted-orphan', provider='modal', owner=owner_b, data={})
    await ledger.attach('unadopted-orphan', {'sandbox_id': 'sb-orphan'}, resource_id='sb-orphan')
    # 3. Old attached entry where `is_adopted` raises -> recorded in `failed`, sweep continues.
    await ledger.open('adopted-check-err', provider='modal', owner=owner_a, data={})
    await ledger.attach('adopted-check-err', {'sandbox_id': 'sb-err'}, resource_id='sb-err')

    # Advance 10 minutes and attach `young-attached` so it's younger than `min_unadopted_age` (5m),
    # plus open a young unattached entry so we verify callable resolver is NOT invoked for young entries.
    now[0] = t0 + timedelta(minutes=8)
    await ledger.attach('young-attached', {'sandbox_id': 'sb-young'}, resource_id='sb-young')
    await ledger.open('young-unattached', provider='modal', owner=owner_a, data={})

    # Also test old unattached entries where resolver returns None (`skipped`) or raises (`failed`).
    now[0] = t0 - timedelta(hours=2)
    await ledger.open('resolver-none', provider='modal', owner=owner_a, data={})
    await ledger.open('resolver-boom', provider='modal', owner=owner_b, data={})

    now[0] = t0 + timedelta(minutes=10)
    resolved_keys: list[str] = []
    released_by: list[tuple[str, str]] = []

    class _TenantHolder:
        def __init__(self, tenant: str) -> None:
            self._tenant = tenant

        @property
        def provider(self) -> str:
            return 'modal'

        async def release(self, entry: ResourceEntry) -> ReleaseOutcome:
            released_by.append((self._tenant, entry.key))
            return 'released'

    async def resolve_holder(entry: ResourceEntry) -> HoldsResources | None:
        resolved_keys.append(entry.key)
        if entry.key == 'resolver-none':
            return None
        if entry.key == 'resolver-boom':
            raise RuntimeError('credential decrypt failed')
        return _TenantHolder(entry.owner.id)

    async def is_adopted(entry: ResourceEntry) -> bool:
        if entry.key == 'adopted-check-err':
            raise RuntimeError('db timeout')
        return entry.key == 'adopted-live'

    with pytest.raises(ValueError, match='min_unadopted_age'):
        await sweep_abandoned_resources(ledger, resolve_holder, is_adopted=is_adopted)
    with pytest.raises(ValueError, match='min_unadopted_age'):
        await sweep_abandoned_resources(
            ledger, resolve_holder, is_adopted=is_adopted, min_unadopted_age=timedelta(seconds=-1)
        )

    # Non-bool return from `is_adopted` (such as forgotten `return` -> `None`) fails safely into `report.failed`
    # rather than silently releasing a live resource!
    none_report = await sweep_abandoned_resources(
        ledger,
        resolve_holder,
        min_unattached_age=timedelta(hours=1),
        is_adopted=lambda _e: None,  # pyright: ignore[reportArgumentType]
        min_unadopted_age=timedelta(minutes=5),
        now=lambda: now[0],
    )
    assert any(f.key == 'adopted-live' and isinstance(f.error, TypeError) for f in none_report.failed)
    assert await ledger.get('adopted-live') is not None

    # Adoption completing while a slow `holders` resolver is running is caught by the second `is_adopted` check!
    adopted_mid_sweep: set[str] = {'adopted-live', 'adopted-check-err'}

    async def racy_resolve_holder(entry: ResourceEntry) -> HoldsResources | None:
        if entry.key == 'unadopted-orphan':
            # Host finishes saving the ref to its DB while credentials are being fetched.
            adopted_mid_sweep.add('unadopted-orphan')
        return await resolve_holder(entry)

    racy_report = await sweep_abandoned_resources(
        ledger,
        racy_resolve_holder,
        min_unattached_age=timedelta(hours=1),
        is_adopted=lambda e: e.key in adopted_mid_sweep,
        min_unadopted_age=timedelta(minutes=5),
        now=lambda: now[0],
    )
    assert racy_report.released == ()
    assert await ledger.get('unadopted-orphan') is not None

    report = await sweep_abandoned_resources(
        ledger,
        resolve_holder,
        min_unattached_age=timedelta(hours=1),
        is_adopted=is_adopted,
        min_unadopted_age=timedelta(minutes=5),
        now=lambda: now[0],
    )
    assert report.released == ('unadopted-orphan',)
    assert report.pending == ('young-attached', 'young-unattached')
    assert report.skipped == ('resolver-none',)
    assert {f.key for f in report.failed} == {'adopted-check-err', 'resolver-boom'}
    assert released_by == [('b', 'unadopted-orphan')]
    # Holder resolver was NEVER called for adopted live entries or young pending entries!
    assert 'adopted-live' not in resolved_keys
    assert 'young-attached' not in resolved_keys
    assert 'young-unattached' not in resolved_keys

    # Callable resolver also works with `release_owner_resources` (sync resolver, skipping young pending, collecting errors).
    owner_c = ResourceOwner('tenant', 'c')
    await ledger.open('c-young', provider='modal', owner=owner_c, data={})
    await ledger.open('c-attached', provider='modal', owner=owner_c, data={})
    await ledger.attach('c-attached', {'sandbox_id': 'sb-c'}, resource_id='sb-c')
    await ledger.open('c-none', provider='modal', owner=owner_c, data={})
    await ledger.attach('c-none', {'sandbox_id': 'sb-c-none'}, resource_id='sb-c-none')
    await ledger.open('c-err', provider='modal', owner=owner_c, data={})
    await ledger.attach('c-err', {'sandbox_id': 'sb-c-err'}, resource_id='sb-c-err')

    owner_resolved: list[str] = []

    def sync_resolve(entry: ResourceEntry) -> HoldsResources | None:
        owner_resolved.append(entry.key)
        if entry.key == 'c-none':
            return None
        if entry.key == 'c-err':
            raise RuntimeError('vault down')
        return _TenantHolder('c')

    owner_report = await release_owner_resources(
        ledger,
        sync_resolve,
        owner=owner_c,
        min_unattached_age=timedelta(hours=1),
        now=lambda: now[0] + timedelta(minutes=1),
    )
    assert owner_report.released == ('c-attached',)
    assert owner_report.pending == ('c-young',)
    assert owner_report.skipped == ('c-none',)
    assert len(owner_report.failed) == 1 and owner_report.failed[0].key == 'c-err'
    assert 'c-young' not in owner_resolved
    assert _TenantHolder('x').provider == 'modal'


async def test_edge_branches_mapping_holders_claim_errors_contended_close_and_non_dict_retry() -> None:
    t0 = datetime(2026, 1, 1, 12, 0, tzinfo=UTC)
    owner = ResourceOwner('conversation', 'edge')

    class _SimpleHolder:
        @property
        def provider(self) -> str:
            return 'modal'

        async def release(self, entry: ResourceEntry) -> ReleaseOutcome:
            del entry
            return 'released'

    holder = _SimpleHolder()
    assert holder.provider == 'modal'

    # Mapping `holders`, naive `now()`, negative `min_unattached_age` in sweep, and non-dict retry `open()`.
    ledger = InMemoryResourceLedger(clock=lambda: t0)
    await ledger.open('list-data', provider='modal', owner=owner, data=['a'])
    await ledger.open('list-data', provider='modal', owner=owner, data=['b'])
    [retried] = await ledger.entries(owner=owner)
    assert retried.data == ['b']
    await ledger.attach('list-data', ['c'])

    with pytest.raises(ValueError, match='non-negative'):
        await sweep_abandoned_resources(ledger, {'modal': holder}, min_unattached_age=timedelta(seconds=-1))

    await ledger.open('young-naive', provider='modal', owner=owner, data={})
    with pytest.raises(ValueError, match='timezone-aware'):
        await release_owner_resources(ledger, {'modal': holder}, owner=owner, now=lambda: datetime(2026, 1, 1))

    # Mapping `holders` released `list-data` before hitting the naive `now()` on `young-naive`; now release `young-naive`.
    map_report = await release_owner_resources(
        ledger, {'modal': holder}, owner=owner, now=lambda: t0 + timedelta(hours=2)
    )
    assert map_report.released == ('young-naive',)

    # Entry closing concurrently during `_claim_with_retry` is silently skipped (not `contended`).
    class _DisappearingOnClaimLedger(InMemoryResourceLedger):
        async def claim_for_release(self, key: str, *, expected_revision: str) -> str | None:
            del expected_revision
            await self.close(key)
            return None

    disappear = _DisappearingOnClaimLedger(clock=lambda: t0)
    await disappear.open('vanished', provider='modal', owner=owner, data={})
    assert await release_owner_resources(disappear, {'modal': holder}, owner=owner) == ReleaseReport()

    # Exception in `claim_for_release` is collected in `failed` in both owner release and sweep.
    class _ClaimBoomLedger(InMemoryResourceLedger):
        async def claim_for_release(self, key: str, *, expected_revision: str) -> str | None:
            del key, expected_revision
            raise RuntimeError('claim db error')

    boom = _ClaimBoomLedger(clock=lambda: t0)
    await boom.open('k-boom', provider='modal', owner=owner, data={})
    owner_boom = await release_owner_resources(boom, {'modal': holder}, owner=owner)
    assert len(owner_boom.failed) == 1 and owner_boom.failed[0].key == 'k-boom'
    sweep_boom = await sweep_abandoned_resources(boom, {'modal': holder}, now=lambda: t0 + timedelta(hours=2))
    assert len(sweep_boom.failed) == 1 and sweep_boom.failed[0].key == 'k-boom'

    # Contended `close()` returning `False` lands in `report.contended`.
    class _ContendedCloseLedger(InMemoryResourceLedger):
        async def close(self, key: str, *, expected_revision: str | None = None) -> bool:
            del key, expected_revision
            return False

    contended_close = _ContendedCloseLedger(clock=lambda: t0)
    await contended_close.open('k-cc', provider='modal', owner=owner, data={})
    await contended_close.attach('k-cc', {'sandbox_id': 'sb-1'})
    cc_report = await release_owner_resources(contended_close, {'modal': holder}, owner=owner)
    assert cc_report == ReleaseReport(contended=('k-cc',))

    # Exception in `get()` after contended `_claim_with_retry` lands in `report.failed`.
    class _GetBoomAfterContendedClaimLedger(InMemoryResourceLedger):
        def __init__(self) -> None:
            super().__init__(clock=lambda: t0)
            self._get_calls = 0

        async def claim_for_release(self, key: str, *, expected_revision: str) -> str | None:
            del key, expected_revision
            return None

        async def get(self, key: str) -> ResourceEntry | None:
            self._get_calls += 1
            if self._get_calls > 8:
                raise RuntimeError('get db error')
            return await super().get(key)

    get_boom = _GetBoomAfterContendedClaimLedger()
    await get_boom.open('k-get-boom', provider='modal', owner=owner, data={})
    gb_report = await release_owner_resources(get_boom, {'modal': holder}, owner=owner)
    assert len(gb_report.failed) == 1 and gb_report.failed[0].key == 'k-get-boom'
