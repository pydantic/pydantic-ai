// Before the `pax` name, the page kept its state under `clai-` keys: move them once, before anything reads them.
// Storage that is full or blocked keeps what it holds, so the page still starts.
try {
  for (const storage of [localStorage, sessionStorage]) {
    for (const key of Object.keys(storage)) {
      if (!key.startsWith('clai-')) continue
      const renamed = `pax-${key.slice('clai-'.length)}`
      const value = storage.getItem(key)
      if (storage.getItem(renamed) === null && value !== null) storage.setItem(renamed, value)
      storage.removeItem(key)
    }
  }
} catch {}
