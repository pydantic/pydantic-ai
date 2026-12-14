const DRAFT_PREFIX = 'clai-draft:'
/** Keep the most recently edited sessions so closed ones age out on their own. */
const DRAFT_LIMIT = 50
/** Cap total stored characters so text drafts stay well within `localStorage`'s budget. */
const MAX_TOTAL_CHARS = 200_000
/** Drop drafts left untouched this long, so abandoned ones don't linger indefinitely. */
const MAX_AGE_MS = 30 * 24 * 60 * 60 * 1000

export type Drafts = ReadonlyMap<string, string>

interface StoredDraft {
  id: string
  at: number
  text: string
}

let lastAt = 0
/** In-tab summary of persisted draft sizes so ordinary edits avoid rescanning `localStorage` on every keystroke. */
let cachedLengths: Map<string, number> | null = null
let cachedChars = 0
let cachedStorageLength = -1
let cachedOldestAt = 0

window.addEventListener('storage', (event) => {
  if (event.key === null || event.key.startsWith(DRAFT_PREFIX)) cachedLengths = null
})

function syncCache(kept: readonly StoredDraft[]): void {
  try {
    const lengths = new Map<string, number>()
    let chars = 0
    let oldest = Infinity
    for (const entry of kept) {
      lengths.set(entry.id, entry.text.length)
      chars += entry.text.length
      oldest = Math.min(oldest, entry.at)
    }
    cachedLengths = lengths
    cachedChars = chars
    cachedOldestAt = oldest
    cachedStorageLength = localStorage.length
  } catch {
    cachedLengths = null
  }
}

function nextTimestamp(): number {
  const now = Date.now()
  lastAt = now > lastAt ? now : lastAt + 1
  return lastAt
}

function draftKey(id: string): string {
  return `${DRAFT_PREFIX}${id}`
}

function parseDraft(id: string, raw: string | null): StoredDraft | null {
  if (!id || raw === null) return null
  try {
    const parsed: unknown = JSON.parse(raw)
    if (typeof parsed !== 'object' || parsed === null || Array.isArray(parsed)) return null
    const { at, text } = parsed as { at?: unknown; text?: unknown }
    if (typeof at !== 'number' || !Number.isFinite(at) || typeof text !== 'string' || !text) return null
    return { id, at, text }
  } catch {
    return null
  }
}

/** Read every valid `clai-draft:<id>` entry currently in `localStorage`, oldest first, removing invalid ones. */
function readStoredDrafts(): StoredDraft[] | null {
  const found: StoredDraft[] = []
  try {
    const invalid: string[] = []
    for (let i = 0; i < localStorage.length; i++) {
      const key = localStorage.key(i)
      if (!key?.startsWith(DRAFT_PREFIX)) continue
      const entry = parseDraft(key.slice(DRAFT_PREFIX.length), localStorage.getItem(key))
      if (entry) found.push(entry)
      else invalid.push(key)
    }
    for (const key of invalid) localStorage.removeItem(key)
  } catch {
    cachedLengths = null
    return null
  }
  found.sort((a, b) => a.at - b.at || (a.id < b.id ? -1 : a.id > b.id ? 1 : 0))
  return found
}

/** Split `entries` (oldest first) into the newest entries within the count and character limits and the ones to drop. */
function partitionDrafts(entries: readonly StoredDraft[]): { kept: StoredDraft[]; dropped: StoredDraft[] } {
  const kept: StoredDraft[] = []
  const dropped: StoredDraft[] = []
  let chars = 0
  let full = false
  const oldest = Date.now() - MAX_AGE_MS
  for (let i = entries.length - 1; i >= 0; i--) {
    const entry = entries[i]
    if (!entry) continue
    if (entry.text.length > MAX_TOTAL_CHARS || entry.at < oldest) {
      dropped.push(entry)
      continue
    }
    if (full || kept.length >= DRAFT_LIMIT || chars + entry.text.length > MAX_TOTAL_CHARS) {
      full = true
      dropped.push(entry)
      continue
    }
    kept.push(entry)
    chars += entry.text.length
  }
  kept.reverse()
  return { kept, dropped }
}

/** Remove stored drafts beyond the limits, returning the ones kept. */
function pruneDrafts(entries: readonly StoredDraft[]): StoredDraft[] {
  const { kept, dropped } = partitionDrafts(entries)
  for (const entry of dropped) localStorage.removeItem(draftKey(entry.id))
  syncCache(kept)
  return kept
}

/** The draft stored for `id`, or `null` when none is stored or storage is unreadable. */
export function storedDraft(id: string): string | null {
  try {
    return parseDraft(id, localStorage.getItem(draftKey(id)))?.text ?? null
  } catch {
    return null
  }
}

/** Load saved per-session text drafts from `localStorage`, ignoring unreadable or invalid entries. */
export function loadDrafts(): Drafts {
  const entries = readStoredDrafts()
  if (!entries) return new Map()
  let kept: readonly StoredDraft[]
  try {
    kept = pruneDrafts(entries)
  } catch {
    cachedLengths = null
    kept = partitionDrafts(entries).kept
  }
  return new Map(kept.map((entry) => [entry.id, entry.text]))
}

/** Drop the entries of `map` set longest ago beyond `DRAFT_LIMIT`, as stored drafts are. */
function latest<V>(map: Map<string, V>): Map<string, V> {
  for (const key of map.keys()) {
    if (map.size <= DRAFT_LIMIT) break
    map.delete(key)
  }
  return map
}

/** Return `drafts` with `id` updated to `text` as the latest, or removed when empty. */
export function setSessionDraft(drafts: Drafts, id: string, text: string): Drafts {
  if (!text) {
    if (!drafts.has(id)) return drafts
    const next = new Map(drafts)
    next.delete(id)
    return next
  }
  if (drafts.get(id) === text) return drafts
  const next = new Map(drafts)
  next.delete(id)
  return latest(next.set(id, text))
}

/** Count a new revision of `id`'s draft in `revisions`, which keeps the latest drafts' as `setSessionDraft` does. */
export function nextRevision(revisions: Map<string, number>, id: string): number {
  const revision = (revisions.get(id) ?? 0) + 1
  revisions.delete(id)
  latest(revisions.set(id, revision))
  return revision
}

/** Persist one session's draft under its own `localStorage` key, removing it when empty or oversized and pruning overflow. */
export function saveSessionDraft(id: string, text: string): void {
  if (!id) return
  try {
    const cacheValid =
      cachedLengths !== null && localStorage.length === cachedStorageLength && cachedOldestAt >= Date.now() - MAX_AGE_MS
    if (!text || text.length > MAX_TOTAL_CHARS) {
      localStorage.removeItem(draftKey(id))
      if (cacheValid && cachedLengths !== null) {
        const prev = cachedLengths.get(id)
        if (prev !== undefined) {
          cachedChars -= prev
          cachedLengths.delete(id)
        }
        cachedStorageLength = localStorage.length
      } else {
        cachedLengths = null
      }
      return
    }
    localStorage.setItem(draftKey(id), JSON.stringify({ at: nextTimestamp(), text }))
    if (cacheValid && cachedLengths !== null) {
      const prev = cachedLengths.get(id)
      const nextCount = cachedLengths.size + (prev === undefined ? 1 : 0)
      const nextChars = cachedChars - (prev ?? 0) + text.length
      if (nextCount <= DRAFT_LIMIT && nextChars <= MAX_TOTAL_CHARS) {
        cachedLengths.set(id, text.length)
        cachedChars = nextChars
        cachedStorageLength = localStorage.length
        return
      }
    }
    const entries = readStoredDrafts()
    if (entries) pruneDrafts(entries)
  } catch {
    // Nothing to do: editing keeps working in memory.
    cachedLengths = null
  }
}
