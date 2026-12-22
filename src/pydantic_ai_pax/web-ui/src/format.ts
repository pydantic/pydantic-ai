/** What a thrown value says: an `Error`'s message, anything else as a string. */
export function errorMessage(error: unknown): string {
  return error instanceof Error ? error.message : String(error)
}

/** `1234` as `1.2k`, `56789` as `57k`, `1500000` as `1.5M`; `?` when unknown. */
export function compact(tokens: number | null | undefined): string {
  if (tokens === null || tokens === undefined) return '?'
  // From the count that would round to `1000k`, as the TUI's status row switches.
  if (tokens >= 999_500) return `${Number((tokens / 1_000_000).toFixed(1))}M`
  if (tokens < 1000) return String(tokens)
  return `${(tokens / 1000).toFixed(tokens >= 10000 ? 0 : 1)}k`
}

/** `75` seconds as `1m 15s`, `4.2` as `4.2s`. */
export function duration(seconds: number): string {
  if (seconds < 10) return `${Math.min(seconds, 9.9).toFixed(1)}s`
  if (seconds < 60) return `${Math.floor(seconds)}s`
  return `${Math.floor(seconds / 60)}m ${Math.floor(seconds % 60)}s`
}

/** The last part of `path`, split at `/` or, as on Windows, `\`; `path` itself when it has none. */
export function basename(path: string): string {
  return path.split(/[\\/]/).filter(Boolean).pop() ?? path
}

/** `path` with its home folder, `/Users/NAME`, `/home/NAME` or `C:\Users\NAME`, as `~`. */
export function tilde(path: string): string {
  return path.replace(/^(?:\/(?:Users|home)\/[^/]+|[A-Za-z]:[\\/]Users[\\/][^\\/]+)(?=$|[\\/])/, '~')
}
