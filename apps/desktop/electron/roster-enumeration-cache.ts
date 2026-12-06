/**
 * Single-flight + short-TTL deduplication for Electron main's multi-source
 * roster enumeration (`enumerateRegistryAgentSources`).
 *
 * The renderer's 5-second Bot Mode roster poll invokes BOTH
 * `hermes:plugin-profile-routes` and `hermes:agents:roster` on every tick, and
 * both IPCs enumerate the exact same connection registry (`GET /api/profiles`).
 * Coalescing in-flight calls and reusing clean results within a short window
 * (strictly shorter than the 5s poll cadence) eliminates the duplicate
 * `GET /api/profiles` round-trip per tick without delaying recovery on errors
 * or hiding connection-registry edits.
 *
 * Safety invariants:
 * - Fingerprints the REAL `RegistryConnection` fields (`url`, `host`, `port`,
 *   `user`, `keyPath`, `remoteHermesPath`, `remoteProfile`, `authMode`,
 *   `org`, `name`, plus a SHA-256 digest of auth material: `token`, `headers`,
 *   `ownerTokens`) and an optional external auth/config `revision`.
 * - Tracks cache generation + flight sequence so an invalidated slow flight
 *   completing after a newer invalidation or flight NEVER overwrites a newer
 *   cache entry.
 */

import crypto from 'node:crypto'

export interface RosterEnumerationConnectionLike {
  authMode?: string
  headers?: unknown
  host?: string
  id: string
  keyPath?: string
  kind: string
  label?: string
  name?: string
  org?: string
  ownerTokens?: unknown
  port?: null | number
  remoteHermesPath?: string
  remoteProfile?: string
  token?: unknown
  url?: string
  user?: string
}

export interface RosterEnumerationRegistryLike {
  connections: ReadonlyArray<RosterEnumerationConnectionLike>
  primary?: null | string
  version?: number
}

export interface RosterEnumerationEntryLike {
  error?: string
  profiles: null | string[]
}

function stableAuthDigest(value: unknown): string {
  if (value === undefined || value === null || value === '') {
    return ''
  }

  const normalized =
    typeof value === 'string'
      ? value
      : JSON.stringify(
          value,
          (_key, v) =>
            v && typeof v === 'object' && !Array.isArray(v)
              ? Object.keys(v)
                  .sort()
                  .reduce<Record<string, unknown>>((acc, k) => {
                    acc[k] = (v as Record<string, unknown>)[k]

                    return acc
                  }, {})
              : v
        )

  return crypto.createHash('sha256').update(normalized).digest('hex').slice(0, 16)
}

export function rosterRegistryFingerprint(
  registry: RosterEnumerationRegistryLike,
  revision?: null | number | string
): string {
  return JSON.stringify({
    connections: (registry.connections || []).map(c => [
      c.id,
      c.kind,
      c.authMode ?? '',
      c.url ?? '',
      c.host ?? '',
      c.port ?? '',
      c.user ?? '',
      c.keyPath ?? '',
      c.remoteHermesPath ?? '',
      c.remoteProfile ?? '',
      c.org ?? '',
      c.name ?? '',
      stableAuthDigest(c.token),
      stableAuthDigest(c.headers),
      stableAuthDigest(c.ownerTokens)
    ]),
    primary: registry.primary ?? '',
    revision: revision ?? '',
    version: registry.version ?? ''
  })
}

export interface RosterEnumerationCacheOptions {
  now?: () => number
  /** Optional external revision signal (e.g. token epoch / connection config mtime)
   *  included in the cache key so external auth/config edits bust the cache. */
  revision?: () => null | number | string
  ttlMs?: number
}

export function createRosterEnumerationCache<
  TRegistry extends RosterEnumerationRegistryLike,
  TEntry extends RosterEnumerationEntryLike
>(
  enumerate: (registry: TRegistry) => Promise<TEntry[]>,
  { now = () => Date.now(), revision, ttlMs = 2_000 }: RosterEnumerationCacheOptions = {}
) {
  let generation = 0
  let latestFlightSeq = 0
  let inflight: { generation: number; key: string; promise: Promise<TEntry[]>; seq: number } | null = null
  let cached: { expiresAt: number; generation: number; key: string; result: TEntry[] } | null = null

  return {
    getGeneration() {
      return generation
    },
    invalidate() {
      generation += 1
      inflight = null
      cached = null
    },
    async run(registry: TRegistry): Promise<TEntry[]> {
      const startRevision = revision?.()
      const key = rosterRegistryFingerprint(registry, startRevision)
      const currentNow = now()

      if (cached && cached.key === key && cached.generation === generation && currentNow < cached.expiresAt) {
        return cached.result
      }

      if (inflight && inflight.key === key && inflight.generation === generation) {
        return inflight.promise
      }

      const flightGeneration = generation
      const flightSeq = ++latestFlightSeq

      const promise = enumerate(registry)
        .then(result => {
          // Do not cache hard failures so a recovering gateway is retried on
          // the next call; connect-on-demand SSH placeholders are normal.
          const hasFailure = result.some(entry => Boolean(entry.error) && entry.error !== 'connect-on-demand')

          // Publish ONLY if this flight's generation, sequence, AND external
          // revision are still current — an invalidated, credential-replaced,
          // or superseded slow flight can NEVER overwrite a newer cache entry.
          if (
            !hasFailure &&
            ttlMs > 0 &&
            flightGeneration === generation &&
            flightSeq === latestFlightSeq &&
            revision?.() === startRevision
          ) {
            cached = { expiresAt: now() + ttlMs, generation: flightGeneration, key, result }
          }

          return result
        })
        .finally(() => {
          if (inflight?.promise === promise) {
            inflight = null
          }
        })

      inflight = { generation: flightGeneration, key, promise, seq: flightSeq }

      return promise
    }
  }
}
