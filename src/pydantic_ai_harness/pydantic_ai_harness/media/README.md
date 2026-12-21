# Media Externalization

> [!NOTE]
> Import these helpers from their submodule; there is no top-level `pydantic_ai_harness` re-export:
>
> ```python
> from pydantic_ai_harness.media import (
>     FileMediaStore,
>     S3MediaStore,
>     SqliteMediaStore,
>     externalize_media,
>     restore_media,
> )
> ```
>
> While Pydantic AI Harness is on 0.x releases, the API may change between minor releases; when it does, deprecation warnings and release-note migration guidance tell you (or your agent) exactly how to upgrade. See the [version policy](https://pydantic.dev/docs/ai/harness/#version-policy).

Content-addressed media stores and walker helpers that move large binary and text payloads out of Pydantic AI message history, replacing them with short `media+sha256://` URIs. [`StepPersistence`](../step_persistence/) uses these stores to keep run snapshots small.

This package does not define an agent capability.

[Source](https://github.com/pydantic/pydantic-ai/tree/main/src/pydantic_ai_harness/pydantic_ai_harness/media/)

## Why content-addressing

A conversation with images, audio, other `BinaryContent`, or large text parts (such as large tool returns) inlines those payloads into every persisted snapshot. Content-addressed stores derive each URI from the payload's SHA-256 hash, so identical bytes are written once no matter how many messages or snapshots reference them. Moving to a different store backend is a one-line swap because the URI does not change.

## Stores

Every store implements the `MediaStore` protocol (`put`, `get`, `exists`, `public_url`, and `get_metadata`), all async and content-addressed.

| Store | Backed by | Use when |
|---|---|---|
| `FileMediaStore(directory=...)` | A directory on the machine running the agent, not in the workspace | Local runs and tests |
| `SqliteMediaStore(...)` | A SQLite database on the machine running the agent, not in the workspace | A single-file store that travels with the data |
| `S3MediaStore(...)` | S3 or an S3-compatible bucket | Shared or production storage |
| `MongoMediaStore(...)` | MongoDB (SHA-256-addressed chunking) | A MongoDB deployment; blobs larger than one BSON document, split so no chunk hits the 16 MiB cap |
| `PostgresMediaStore(...)` | PostgreSQL (one `BYTEA` row per blob) | A PostgreSQL deployment; blobs up to 1 GB |

`S3MediaStore` uses path-style URLs plus handrolled SigV4, so it is compatible with AWS S3, Cloudflare R2 (`region='auto'`), MinIO, and other S3-compatible providers. It uses PUT/GET/HEAD only: no multipart, lifecycle, or listing. `SqliteMediaStore` accepts `connection=` instead of `database=` to share a `sqlite3.Connection`. On that connection, `put` commits its insert when no transaction is open and otherwise leaves the commit to you; a Python 3.12+ `autocommit=False` connection always has one open. The store's first call creates its table without committing, so inside your transaction the table lands when you commit. A connection the store opens from `database=` waits up to 30 seconds for another writer before raising `database is locked`; a `connection=` keeps whatever timeout the caller set.

`MongoMediaStore` needs the `mongodb` extra (`pymongo>=4.17.0`) and is imported the same way (`from pydantic_ai_harness.media import MongoMediaStore`). Pass a shared `AsyncMongoClient` as `client=`, or a connection string as `db_url=` (the store then owns the client; call `await store.aclose()` to release it). `database=` is always required.

Each blob is stored as SHA-256-addressed chunks in a chunk collection with one manifest document per blob (`_id = <digest>`), which keeps documents under MongoDB's 16 MiB BSON limit while preserving content-addressed deduplication. `put` takes the full payload as `bytes` and `get` reassembles all chunks in memory (there is no streaming API), verifying the reassembled bytes against the URI's SHA-256 (`ValueError` on missing or corrupt chunks). Writers with different `chunk_size_bytes` do not overwrite each other's chunks. The manifest holds `MediaContext.metadata` inline and is not chunked, so keep per-blob metadata small.

uv:

```bash
uv add "pydantic-ai-harness[mongodb]"
```

pip:

```bash
pip install "pydantic-ai-harness[mongodb]"
```

`collection=` (default `'media'`) names the manifest collection and derives the chunk collection as `<collection>_chunks`; names outside `[A-Za-z_][A-Za-z0-9_]*` are rejected. `chunk_size_bytes=` (default 8 MiB) sets the split size and is rejected below 1 byte or above 16 MiB minus 64 KiB for chunk document overhead. On its first `put` or `get`, the store creates a compound `(files_id, n)` index on the chunk collection so reassembly avoids collection scans. The connecting user needs index-creation privileges, and an already-populated collection pays the index build on that first call.

`PostgresMediaStore` takes a caller-owned asyncpg-compatible pool, described by the `PostgresPool` protocol exported from this package. The harness imports no driver and defines no extra for it: the application installs the driver and owns the pool, and the store does not close it. Each blob is one row in the `media` table (`table=` renames it; names outside `[a-z_][a-z0-9_]*` or longer than 63 characters are rejected, lowercase because PostgreSQL folds unquoted identifiers and `'Media'` would share a table with `'media'`), keyed by its sha256 digest, so a second `put` of the same bytes is a no-op (`ON CONFLICT (sha256) DO NOTHING`). The bytes are one `BYTEA` value, which PostgreSQL caps at 1 GB, and there is no streaming API, so a blob has to fit in process memory in both directions.

uv:

```bash
uv add asyncpg
```

pip:

```bash
pip install asyncpg
```

On its first operation the store issues `CREATE TABLE IF NOT EXISTS` in a transaction that first takes `pg_advisory_xact_lock` on a hash of the table name, so processes that start together do not collide. It skips that statement when the table already exists, so only the call that creates it needs `CREATE` on the schema: after that, a role granted `SELECT` and `INSERT` on the table is enough. There is no migration step: an existing `media` table with a different layout is left as it is and the first `put` or `get` fails on a missing column, so pass `table=` when the database already has a table of that name.

```python
import asyncpg

from pydantic_ai_harness.media import PostgresMediaStore


async def build_media_store() -> tuple[PostgresMediaStore, asyncpg.Pool]:
    pool = await asyncpg.create_pool('postgres://localhost/app')
    return PostgresMediaStore(pool), pool
```

Close the returned pool during application shutdown. The store does not manage it.

A `KeyStrategy` controls the on-store layout for `FileMediaStore` and `S3MediaStore` (`SqliteMediaStore`, `MongoMediaStore`, and `PostgresMediaStore` key on the digest itself, so they take `table=` / `collection=` instead), and a `PublicUrlResolver` (or `make_static_public_url`) turns a stored URI into a public URL when the store is served over HTTP. If the target model doesn't accept that URL type, Pydantic AI providers download the bytes, so a URL costs a download, not a failed request. `FileMediaStore` rejects a URI that is not `media+sha256://<hex>` before calling the strategy.

`get_metadata(uri)` round-trips the user-supplied `metadata` mapping on all five stores (S3 sends metadata as signed `x-amz-meta-*` headers read back from HEAD; keys must match `[A-Za-z0-9-]+` and come back lowercased) and raises `FileNotFoundError` for a blob that was never stored. On `FileMediaStore` a later `put` of the same bytes with metadata replaces it; on `S3MediaStore` every `put` replaces it, so one without metadata clears it; the SQLite, MongoDB, and PostgreSQL stores keep the first. On Disk and S3 this holds for puts that resolve to the same key, which a custom `key_strategy` may not. `get_metadata` never returns `media_type`, which S3 sends as `Content-Type` and the database stores keep in a column.

## Walker helpers

`externalize_media` and `restore_media` walk the JSON form of a message history and swap payloads for URIs and back. `externalize_media` raises `TypeError` for anything that is not a JSON tree, such as a message object or `bytes`.

```python
from pydantic_ai import ModelMessagesTypeAdapter

from pydantic_ai_harness.media import FileMediaStore, externalize_media, restore_media

store = FileMediaStore(directory='./media')

# Replace binary and text payloads at or above the threshold with media+sha256:// URIs.
tree = ModelMessagesTypeAdapter.dump_python(messages, mode='json')
lean = await externalize_media(tree, media_store=store, threshold_bytes=32_000)

# Later, rehydrate the URIs back into the original parts.
messages = ModelMessagesTypeAdapter.validate_python(await restore_media(lean, media_store=store))
```

`externalize_media` externalizes both large `BinaryContent` and large text: any message part whose string `content` is at least `threshold_bytes` UTF-8 bytes (`TextPart`, `ThinkingPart`, a string-returning `ToolReturnPart`, a string-valued `UserPromptPart`), plus any `TextContent` element travelling inside a `UserPromptPart.content` sequence or a `ToolReturn`, including a `StructuredContent`, whose rendered text is externalized while its structured `value` stays inline. The same `threshold_bytes` governs both binary and text. Payloads below the threshold stay inline, and `restore_media` re-inlines binary and text symmetrically. `BinaryContent` `data` that is not canonical base64 stays inline, since a tool can return a dict of the same shape. `media_uri_for` and `parse_media_uri` give you the raw URI round-trip if you need to key media yourself.

Compatibility is upgrade-only: the current `restore_media` reads snapshots written by earlier releases. An older release fails on externalized text, and reads escaped markers without restoring the caller's original keys. A current reader raises `ValueError` on a marker format newer than itself. Keep a current reader for persisted snapshots.

Payloads (such as tool returns) that use the same keys as the internal marker format are escaped on write and restored transparently on read. Do not pass an already-externalized tree back into `externalize_media`: restore it first, or existing markers are treated as literal data and wrapped.

## API

| Symbol | Purpose |
|---|---|
| `MediaStore` | Async content-addressed store protocol (`put` / `get` / `exists` / `public_url` / `get_metadata`) |
| `FileMediaStore`, `SqliteMediaStore`, `S3MediaStore`, `MongoMediaStore`, `PostgresMediaStore` | Concrete stores (`MongoMediaStore` needs the `mongodb` extra) |
| `PostgresPool`, `PostgresConnection` | The asyncpg-compatible pool and connection protocols `PostgresMediaStore` accepts |
| `MediaContext` | Per-operation context (`media_type`, `filename`, `metadata`) threaded through store operations |
| `KeyStrategy`, `default_key_strategy` | On-store key layout |
| `PublicUrlResolver`, `make_static_public_url` | Resolve a stored URI to a public URL |
| `externalize_media`, `restore_media` | Walk a JSON message tree to externalize / rehydrate large binary and text payloads |
| `media_uri_for`, `parse_media_uri` | Compute and parse a `media+sha256://` URI |
