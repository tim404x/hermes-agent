import { describe, expect, it, vi } from 'vitest'

import {
  createRosterEnumerationCache,
  type RosterEnumerationRegistryLike,
  rosterRegistryFingerprint
} from './roster-enumeration-cache'

function deferred<T>() {
  let resolve!: (value: T) => void
  let reject!: (error: Error) => void

  const promise = new Promise<T>((res, rej) => {
    resolve = res
    reject = rej
  })

  return { promise, reject, resolve }
}

const REGISTRY_A: RosterEnumerationRegistryLike = {
  connections: [{ id: 'vps', kind: 'remote', url: 'https://vps.example' }],
  primary: 'vps'
}

const REGISTRY_B: RosterEnumerationRegistryLike = {
  connections: [
    { id: 'vps', kind: 'remote', url: 'https://vps.example' },
    { id: 'mac', kind: 'remote', url: 'https://mac.example' }
  ],
  primary: 'vps'
}

describe('createRosterEnumerationCache', () => {
  it('coalesces concurrent calls (profileRoutes + agents) into one GET /api/profiles enumeration', async () => {
    const gate = deferred<Array<{ error?: string; profiles: null | string[] }>>()
    const enumerate = vi.fn(() => gate.promise)
    let clock = 1_000
    const cache = createRosterEnumerationCache(enumerate, { now: () => clock, ttlMs: 2_000 })

    const first = cache.run(REGISTRY_A)
    const second = cache.run(REGISTRY_A)

    expect(enumerate).toHaveBeenCalledTimes(1)

    const rows = [{ profiles: ['default', 'neo'] }]
    gate.resolve(rows)

    await expect(Promise.all([first, second])).resolves.toEqual([rows, rows])
  })

  it('reuses a clean result within the short TTL for back-to-back calls and re-enumerates after TTL', async () => {
    let clock = 10_000
    const enumerate = vi
      .fn<() => Promise<Array<{ error?: string; profiles: null | string[] }>>>()
      .mockResolvedValueOnce([{ profiles: ['default', 'neo'] }])
      .mockResolvedValueOnce([{ profiles: ['default', 'neo', 'maya'] }])

    const cache = createRosterEnumerationCache(enumerate, { now: () => clock, ttlMs: 2_000 })

    const r1 = await cache.run(REGISTRY_A)
    clock += 150
    const r2 = await cache.run(REGISTRY_A)

    expect(enumerate).toHaveBeenCalledTimes(1)
    expect(r2).toEqual(r1)

    clock += 2_000
    const r3 = await cache.run(REGISTRY_A)
    expect(enumerate).toHaveBeenCalledTimes(2)
    expect(r3).toEqual([{ profiles: ['default', 'neo', 'maya'] }])
  })

  it('fingerprints real RegistryConnection url, host, auth, and revision fields so edits bust the cache', async () => {
    let clock = 50_000
    let rev = 1
    const enumerate = vi
      .fn<() => Promise<Array<{ error?: string; profiles: null | string[] }>>>()
      .mockResolvedValue([{ profiles: ['default'] }])

    const cache = createRosterEnumerationCache(enumerate, {
      now: () => clock,
      revision: () => rev,
      ttlMs: 2_000
    })

    const urlV1: RosterEnumerationRegistryLike = {
      connections: [{ host: 'ssh-a.example', id: 'box', kind: 'ssh', port: 22, url: 'https://v1.example', user: 'tim' }],
      primary: 'box'
    }
    const urlV2: RosterEnumerationRegistryLike = {
      connections: [{ host: 'ssh-a.example', id: 'box', kind: 'ssh', port: 22, url: 'https://v2.example', user: 'tim' }],
      primary: 'box'
    }
    const hostV2: RosterEnumerationRegistryLike = {
      connections: [{ host: 'ssh-b.example', id: 'box', kind: 'ssh', port: 22, url: 'https://v2.example', user: 'tim' }],
      primary: 'box'
    }
    const tokenV2: RosterEnumerationRegistryLike = {
      connections: [
        {
          host: 'ssh-b.example',
          id: 'box',
          kind: 'ssh',
          port: 22,
          token: { cipher: 'enc-token-v2' },
          url: 'https://v2.example',
          user: 'tim'
        }
      ],
      primary: 'box'
    }

    expect(rosterRegistryFingerprint(urlV1)).not.toBe(rosterRegistryFingerprint(urlV2))
    expect(rosterRegistryFingerprint(urlV2)).not.toBe(rosterRegistryFingerprint(hostV2))
    expect(rosterRegistryFingerprint(hostV2)).not.toBe(rosterRegistryFingerprint(tokenV2))
    // Secret material is hashed, never stored verbatim in the fingerprint key.
    expect(rosterRegistryFingerprint(tokenV2)).not.toContain('enc-token-v2')

    await cache.run(urlV1)
    await cache.run(urlV2)
    await cache.run(hostV2)
    await cache.run(tokenV2)
    expect(enumerate).toHaveBeenCalledTimes(4)

    // External revision bump busts cache even when registry object is identical.
    rev = 2
    await cache.run(tokenV2)
    expect(enumerate).toHaveBeenCalledTimes(5)

    // Back-to-back call with same revision reuses cache.
    await cache.run(tokenV2)
    expect(enumerate).toHaveBeenCalledTimes(5)
  })

  it('never lets an invalidated slow flight completing after a newer flight overwrite the newer cache entry', async () => {
    let clock = 70_000
    const slowFlight1 = deferred<Array<{ error?: string; profiles: null | string[] }>>()
    const fastFlight2 = deferred<Array<{ error?: string; profiles: null | string[] }>>()

    const enumerate = vi
      .fn<() => Promise<Array<{ error?: string; profiles: null | string[] }>>>()
      .mockImplementationOnce(() => slowFlight1.promise)
      .mockImplementationOnce(() => fastFlight2.promise)

    const cache = createRosterEnumerationCache(enumerate, { now: () => clock, ttlMs: 2_000 })

    // 1. Slow flight #1 starts.
    const p1 = cache.run(REGISTRY_A)
    expect(enumerate).toHaveBeenCalledTimes(1)

    // 2. Cache is invalidated (reconnect / config edit) while flight #1 is still pending.
    cache.invalidate()

    // 3. Fast flight #2 starts and finishes with fresh data.
    const p2 = cache.run(REGISTRY_A)
    expect(enumerate).toHaveBeenCalledTimes(2)
    const freshRows = [{ profiles: ['default', 'fresh-bot'] }]
    fastFlight2.resolve(freshRows)
    await expect(p2).resolves.toEqual(freshRows)

    // 4. Slow invalidated flight #1 finally resolves LATER with stale data!
    const staleRows = [{ profiles: ['default', 'stale-bot'] }]
    slowFlight1.resolve(staleRows)
    await expect(p1).resolves.toEqual(staleRows)

    // 5. Subsequent cache read MUST still return freshRows, NEVER staleRows!
    clock += 100
    await expect(cache.run(REGISTRY_A)).resolves.toEqual(freshRows)
    expect(enumerate).toHaveBeenCalledTimes(2)
  })

  it('misses the cache when the registry changes or invalidate() is called', async () => {
    let clock = 50_000
    const enumerate = vi
      .fn<() => Promise<Array<{ error?: string; profiles: null | string[] }>>>()
      .mockResolvedValue([{ profiles: ['default'] }])

    const cache = createRosterEnumerationCache(enumerate, { now: () => clock, ttlMs: 2_000 })

    await cache.run(REGISTRY_A)
    await cache.run(REGISTRY_B)
    expect(enumerate).toHaveBeenCalledTimes(2)

    cache.invalidate()
    await cache.run(REGISTRY_B)
    expect(enumerate).toHaveBeenCalledTimes(3)
  })

  it('does not cache source errors so recovery is not delayed, while still caching connect-on-demand SSH placeholders', async () => {
    let clock = 80_000
    const enumerate = vi
      .fn<() => Promise<Array<{ error?: string; profiles: null | string[] }>>>()
      .mockResolvedValueOnce([{ error: 'ECONNREFUSED', profiles: null }])
      .mockResolvedValueOnce([{ error: 'connect-on-demand', profiles: null }, { profiles: ['default'] }])

    const cache = createRosterEnumerationCache(enumerate, { now: () => clock, ttlMs: 2_000 })

    await cache.run(REGISTRY_A)
    clock += 100
    await cache.run(REGISTRY_A)
    expect(enumerate).toHaveBeenCalledTimes(2)

    // The 2nd call only had connect-on-demand (normal SSH placeholder) — cached.
    clock += 100
    await cache.run(REGISTRY_A)
    expect(enumerate).toHaveBeenCalledTimes(2)
  })

  it('same-URL OAuth token replacement busts the roster cache immediately even when token map size stays 1', async () => {
    let clock = 90_000
    const tokenMap = new Map<string, string>([['https://vps.example', 'tok-v1']])
    let tokenRevision = 1

    const slowPreReplace = deferred<Array<{ error?: string; profiles: null | string[] }>>()
    const postReplace = deferred<Array<{ error?: string; profiles: null | string[] }>>()
    const enumerate = vi
      .fn<() => Promise<Array<{ error?: string; profiles: null | string[] }>>>()
      .mockResolvedValueOnce([{ profiles: ['default', 'old-user-bot'] }])
      .mockImplementationOnce(() => slowPreReplace.promise)
      .mockImplementationOnce(() => postReplace.promise)

    const cache = createRosterEnumerationCache(enumerate, {
      now: () => clock,
      // Mirrors main.ts: uses monotonic `_nativeTokenRevision`, NOT `_nativeTokens.size`!
      revision: () => `0::${tokenRevision}`,
      ttlMs: 2_000
    })

    // 1. Initial call caches old-user-bot under tok-v1.
    const r1 = await cache.run(REGISTRY_A)
    expect(r1).toEqual([{ profiles: ['default', 'old-user-bot'] }])
    expect(enumerate).toHaveBeenCalledTimes(1)

    // 2. Replace OAuth token for the SAME URL: map size stays 1, but monotonic revision increments + invalidate() runs!
    tokenMap.set('https://vps.example', 'tok-v2')
    expect(tokenMap.size).toBe(1)
    tokenRevision += 1
    cache.invalidate()

    // 3. Call within TTL MUST miss cache and enumerate with tok-v2.
    clock += 100
    const pSlow = cache.run(REGISTRY_A)
    expect(enumerate).toHaveBeenCalledTimes(2)

    // 4. Another same-URL token replacement happens mid-flight!
    tokenMap.set('https://vps.example', 'tok-v3')
    expect(tokenMap.size).toBe(1)
    tokenRevision += 1
    cache.invalidate()

    const pFresh = cache.run(REGISTRY_A)
    expect(enumerate).toHaveBeenCalledTimes(3)
    const freshRows = [{ profiles: ['default', 'new-user-bot'] }]
    postReplace.resolve(freshRows)
    await expect(pFresh).resolves.toEqual(freshRows)

    // Slow pre-replacement flight resolves late — MUST NOT poison cache!
    slowPreReplace.resolve([{ profiles: ['default', 'stale-tok-v2-bot'] }])
    await pSlow

    clock += 100
    await expect(cache.run(REGISTRY_A)).resolves.toEqual(freshRows)
    expect(enumerate).toHaveBeenCalledTimes(3)
  })
})
