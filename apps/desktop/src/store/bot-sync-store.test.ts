// @vitest-environment jsdom
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import type { ChatMessage } from '@/lib/chat-messages'
import { type BotRosterCanonicalEntry, setBotRosterCanonicalRows } from '@/store/bot-roster-canonical'
import {
  type BotSyncMessagesPage,
  clearBotSyncStore,
  dropBotSyncEntry,
  getBotSyncStats,
  getHotBotSyncTail,
  recordLiveBotSyncMessages,
  startBotCanonicalSync
} from '@/store/bot-sync-store'
import { $activeSessionId } from '@/store/session'
import { $sessionTiles, clearAllSessionStates, publishSessionState, recordSessionEventScope } from '@/store/session-states'
import {
  clearTranscriptTails,
  loadTranscriptTail,
  migrateTranscriptTailsForProfile,
  saveTranscriptTail
} from '@/store/transcript-tail-cache'

function makeRosterRow(
  overrides: Partial<BotRosterCanonicalEntry> & { targetProfile: string; canonicalId: string }
): BotRosterCanonicalEntry {
  return {
    canonicalId: overrides.canonicalId,
    connectionId: overrides.connectionId ?? 'conn:vps',
    lastActive: overrides.lastActive ?? 1_700_000_000,
    liveMessageCount: overrides.liveMessageCount ?? 10,
    messageCount: overrides.messageCount ?? 10,
    preview: overrides.preview ?? 'hello',
    profile: overrides.profile ?? overrides.targetProfile,
    resolvedId: overrides.resolvedId ?? overrides.canonicalId,
    targetProfile: overrides.targetProfile,
    updatedAt: overrides.updatedAt ?? 1_700_000_000
  }
}

function makeWirePage(sessionId: string, count = 3, prefix = 'reply'): BotSyncMessagesPage {
  return {
    messages: Array.from({ length: count }, (_, idx) => ({
      content: `${prefix}-${idx}`,
      id: idx + 1,
      role: idx % 2 === 0 ? 'user' : 'assistant',
      timestamp: 1_700_000_000 + idx
    })) as BotSyncMessagesPage['messages'],
    pagination: { limit: 100, order: 'latest' },
    session_id: sessionId,
    total_count: count
  } as unknown as BotSyncMessagesPage
}

function deferred<T>() {
  let resolve!: (value: T) => void
  let reject!: (reason?: unknown) => void
  const promise = new Promise<T>((res, rej) => {
    resolve = res
    reject = rej
  })

  return { promise, reject, resolve }
}

function flushMicrotasks(): Promise<void> {
  return new Promise(resolve => setTimeout(resolve, 0))
}

beforeEach(() => {
  window.localStorage.clear()
  clearBotSyncStore()
  clearTranscriptTails()
  clearAllSessionStates()
  $activeSessionId.set(null)
  $sessionTiles.set([])
  setBotRosterCanonicalRows([])
})

afterEach(() => {
  clearBotSyncStore()
  clearTranscriptTails()
  clearAllSessionStates()
  $activeSessionId.set(null)
  $sessionTiles.set([])
  setBotRosterCanonicalRows([])
})

describe('bot-sync-store (Zero-RTT 6-bot local-first sync)', () => {
  it('hydrates all 6 bots at boot with bounded concurrency and serves exact-scope 0-RTT RAM tails', async () => {
    const bots = ['default', 'atlas', 'apex', 'forge', 'delta', 'kepler']
    let activeFetches = 0
    let peakConcurrency = 0

    const fetchPage = vi.fn(async (sessionId: string) => {
      activeFetches += 1
      peakConcurrency = Math.max(peakConcurrency, activeFetches)
      await new Promise(resolve => setTimeout(resolve, 5))
      activeFetches -= 1

      return makeWirePage(sessionId, 60, `msg-${sessionId}`)
    })

    const dispose = startBotCanonicalSync({
      bootDelayMs: 0,
      fetchPage: fetchPage as never,
      maxConcurrent: 2
    })

    try {
      setBotRosterCanonicalRows(bots.map(bot => makeRosterRow({ canonicalId: `canon-${bot}`, targetProfile: bot })))

      await vi.waitFor(() => {
        expect(fetchPage).toHaveBeenCalledTimes(6)
        expect(getBotSyncStats().entryCount).toBe(6)
      })
      expect(peakConcurrency).toBeLessThanOrEqual(2)

      for (const bot of bots) {
        const scope = { connectionId: 'conn:vps', profile: bot }
        expect(getHotBotSyncTail(`canon-${bot}`, scope)).toHaveLength(60)
        expect(loadTranscriptTail(`canon-${bot}`, scope)).toHaveLength(40)
      }

      // Strict cross-connection & cross-profile isolation:
      // A profile-only local lookup MUST NEVER paint a remote gateway's conversation!
      expect(getHotBotSyncTail('canon-kepler', { connectionId: 'conn:vps', profile: 'atlas' })).toBeNull()
      expect(getHotBotSyncTail('canon-kepler', { connectionId: 'conn:other', profile: 'kepler' })).toBeNull()
      expect(getHotBotSyncTail('canon-kepler', { profile: 'kepler' })).toBeNull()
      expect(getHotBotSyncTail('canon-kepler', 'kepler')).toBeNull()
    } finally {
      dispose()
    }
  })

  it('serializes reads per owner and uses fresh=true when watermark advances mid-flight', async () => {
    const first = deferred<BotSyncMessagesPage>()
    const second = deferred<BotSyncMessagesPage>()
    const seenOpts: Array<{ fresh?: boolean; passive?: boolean } | undefined> = []

    const fetchPage = vi.fn((_id: string, _scope: unknown, opts?: { fresh?: boolean; passive?: boolean }) => {
      seenOpts.push(opts)

      return seenOpts.length === 1 ? first.promise : second.promise
    })

    const dispose = startBotCanonicalSync({
      bootDelayMs: 0,
      fetchPage: fetchPage as never
    })

    try {
      const scope = { connectionId: 'conn:vps', profile: 'apex' }

      // Watermark v1 starts fetch #1.
      setBotRosterCanonicalRows([makeRosterRow({ canonicalId: 'canon-apex', messageCount: 2, targetProfile: 'apex' })])
      await vi.waitFor(() => expect(fetchPage).toHaveBeenCalledTimes(1))
      expect(seenOpts[0]).toEqual({ passive: true })

      // While fetch #1 is still in flight, watermark advances to v2!
      setBotRosterCanonicalRows([
        makeRosterRow({
          canonicalId: 'canon-apex',
          lastActive: 1_700_000_500,
          messageCount: 4,
          preview: 'deal signed',
          targetProfile: 'apex'
        })
      ])
      await flushMicrotasks()

      // Serialized per owner: fetch #2 MUST NOT start until fetch #1 settles!
      expect(fetchPage).toHaveBeenCalledTimes(1)

      // Fetch #1 resolves with stale v1 bytes — MUST NOT commit under v2 watermark!
      first.resolve(makeWirePage('canon-apex', 2, 'stale-v1'))
      await vi.waitFor(() => expect(fetchPage).toHaveBeenCalledTimes(2))
      expect(getHotBotSyncTail('canon-apex', scope)).toBeNull()

      // Fetch #2 MUST pass fresh: true so api/client.ts never coalesces it with fetch #1!
      expect(seenOpts[1]).toEqual({ fresh: true, passive: true })

      second.resolve(makeWirePage('canon-apex', 4, 'fresh-v2'))
      await vi.waitFor(() => expect(getHotBotSyncTail('canon-apex', scope)).toHaveLength(4))
    } finally {
      dispose()
    }
  })

  it('prevents an in-flight prefetch from resurrecting a deleted or gateway-wiped transcript', async () => {
    const first = deferred<BotSyncMessagesPage>()
    const second = deferred<BotSyncMessagesPage>()
    let call = 0
    const fetchPage = vi.fn(() => {
      call += 1

      return call === 1 ? first.promise : second.promise
    })

    const dispose = startBotCanonicalSync({
      bootDelayMs: 0,
      fetchPage: fetchPage as never
    })

    try {
      const scopeA = { connectionId: 'conn:vps', profile: 'atlas' }
      const scopeB = { connectionId: 'conn:vps', profile: 'forge' }

      // 1. Delete while fetch is in flight -> neither RAM nor localStorage gets repopulated.
      setBotRosterCanonicalRows([makeRosterRow({ canonicalId: 'canon-atlas', targetProfile: 'atlas' })])
      await vi.waitFor(() => expect(fetchPage).toHaveBeenCalledTimes(1))

      dropBotSyncEntry('canon-atlas', scopeA)
      first.resolve(makeWirePage('canon-atlas', 3, 'zombie'))
      await flushMicrotasks()

      expect(getHotBotSyncTail('canon-atlas', scopeA)).toBeNull()
      expect(loadTranscriptTail('canon-atlas', scopeA)).toBeNull()

      // 2. Gateway wipe (`clearBotSyncStore`) while fetch is in flight -> neither cache repopulates.
      setBotRosterCanonicalRows([makeRosterRow({ canonicalId: 'canon-forge', targetProfile: 'forge' })])
      await vi.waitFor(() => expect(fetchPage).toHaveBeenCalledTimes(2))

      clearBotSyncStore()
      second.resolve(makeWirePage('canon-forge', 3, 'old-gateway'))
      await flushMicrotasks()

      expect(getHotBotSyncTail('canon-forge', scopeB)).toBeNull()
      expect(loadTranscriptTail('canon-forge', scopeB)).toBeNull()
    } finally {
      dispose()
    }
  })

  it('never lets a slower in-flight REST prefetch overwrite a newer live WS write', async () => {
    const slowFetch = deferred<BotSyncMessagesPage>()
    const fetchPage = vi.fn(() => slowFetch.promise)

    const dispose = startBotCanonicalSync({
      bootDelayMs: 0,
      fetchPage: fetchPage as never
    })

    try {
      const scope = { connectionId: 'conn:vps', profile: 'delta' }

      setBotRosterCanonicalRows([makeRosterRow({ canonicalId: 'canon-delta', targetProfile: 'delta' })])
      await vi.waitFor(() => expect(fetchPage).toHaveBeenCalledTimes(1))

      // Live WS reply arrives while REST prefetch is still in flight.
      const liveMsgs = [{ id: 'live-1', parts: [{ text: 'newest live ws reply', type: 'text' }], role: 'assistant' }] as ChatMessage[]
      recordLiveBotSyncMessages('canon-delta', scope, liveMsgs)

      // Slow REST prefetch finally settles — revision mismatch MUST prevent clobbering liveMsgs!
      slowFetch.resolve(makeWirePage('canon-delta', 5, 'older-rest'))
      await flushMicrotasks()

      const hot = getHotBotSyncTail('canon-delta', scope)
      expect(hot).toHaveLength(1)
      expect(hot?.[0]?.id).toBe('live-1')
    } finally {
      dispose()
    }
  })

  it('mirrors live WS updates for main-pane chats (empty tiles), rejects mismatched tile rotations, and catches tool-result updates', async () => {
    const fetchPage = vi.fn(async (sessionId: string) => makeWirePage(sessionId, 2, 'initial'))
    const dispose = startBotCanonicalSync({
      bootDelayMs: 0,
      fetchPage: fetchPage as never
    })

    try {
      const deltaScope = { connectionId: 'conn:vps', profile: 'delta' }
      const keplerScope = { connectionId: 'conn:vps', profile: 'kepler' }

      setBotRosterCanonicalRows([
        makeRosterRow({ canonicalId: 'canon-delta', targetProfile: 'delta' }),
        makeRosterRow({ canonicalId: 'canon-kepler', targetProfile: 'kepler' })
      ])
      await vi.waitFor(() => expect(fetchPage).toHaveBeenCalledTimes(2))

      // 1. Main-pane Bot Chat (tiles array is EMPTY — normal roster click path!).
      $activeSessionId.set('rt-delta-main')
      recordSessionEventScope({ connectionId: 'conn:vps', profile: 'delta', session_id: 'rt-delta-main' })

      const toolPending = [
        {
          id: 'a-tool',
          parts: [{ args: {}, result: undefined, toolCallId: 'tc-1', toolName: 'terminal', type: 'tool-call' }],
          role: 'assistant'
        }
      ] as unknown as ChatMessage[]

      publishSessionState('rt-delta-main', {
        busy: true,
        messages: toolPending,
        storedSessionId: 'canon-delta'
      } as never)

      expect(getHotBotSyncTail('canon-delta', deltaScope)).toHaveLength(1)

      // Tool result arrives (same length, same id, same busy=true, new array ref with result populated!).
      const toolDone = [
        {
          id: 'a-tool',
          parts: [{ args: {}, result: 'exit 0', toolCallId: 'tc-1', toolName: 'terminal', type: 'tool-call' }],
          role: 'assistant'
        }
      ] as unknown as ChatMessage[]

      publishSessionState('rt-delta-main', {
        busy: true,
        messages: toolDone,
        storedSessionId: 'canon-delta'
      } as never)

      const updatedHot = getHotBotSyncTail('canon-delta', deltaScope)
      const toolPart = updatedHot?.[0]?.parts[0] as { result?: string } | undefined
      expect(toolPart?.result).toBe('exit 0')
      expect(fetchPage).toHaveBeenCalledTimes(2)

      // 2. Rotating tile whose live state already moved to a NEW storedSessionId must NOT overwrite old tip!
      $sessionTiles.set([
        {
          ownerRoute: { connectionId: 'conn:vps', profile: 'kepler', targetProfile: 'kepler' },
          runtimeId: 'rt-kepler-tile',
          storedSessionId: 'canon-kepler',
          title: 'Bot Chat'
        } as never
      ])

      publishSessionState('rt-kepler-tile', {
        busy: false,
        messages: [{ id: 'rotated-msg', parts: [{ text: 'new tip content', type: 'text' }], role: 'assistant' }] as ChatMessage[],
        storedSessionId: 'canon-kepler-rotated-tip'
      } as never)

      // Old tip MUST retain its original 2 initial messages, NOT the rotated tip's message!
      const keplerHot = getHotBotSyncTail('canon-kepler', keplerScope)
      expect(keplerHot).toHaveLength(2)
      expect(keplerHot?.[0]?.id).not.toBe('rotated-msg')
    } finally {
      dispose()
    }
  })

  it('evicts old rotated tip on compaction and invalidates RAM on peer-window storage events and profile renames', async () => {
    const fetchPage = vi.fn(async (sessionId: string) => makeWirePage(sessionId, 3, sessionId))
    const dispose = startBotCanonicalSync({
      bootDelayMs: 0,
      fetchPage: fetchPage as never
    })

    try {
      const scope = { connectionId: 'conn:vps', profile: 'kepler' }

      setBotRosterCanonicalRows([
        makeRosterRow({ canonicalId: 'canon-kepler', resolvedId: 'tip-v1', targetProfile: 'kepler' })
      ])
      await vi.waitFor(() => expect(getHotBotSyncTail('tip-v1', scope)).toHaveLength(3))

      // Compaction rotates tip-v1 -> tip-v2.
      setBotRosterCanonicalRows([
        makeRosterRow({ canonicalId: 'canon-kepler', resolvedId: 'tip-v2', targetProfile: 'kepler' })
      ])
      expect(getHotBotSyncTail('tip-v1', scope)).toBeNull()
      expect(loadTranscriptTail('tip-v1', scope)).toBeNull()
      await vi.waitFor(() => expect(getHotBotSyncTail('tip-v2', scope)).toHaveLength(3))

      // Peer-window deletion via StorageEvent invalidates RAM immediately!
      const storageKey = `hermes.transcript-tail.v2:${JSON.stringify(['conn:vps', 'kepler', 'tip-v2'])}`
      window.dispatchEvent(new StorageEvent('storage', { key: storageKey, newValue: null }))
      expect(getHotBotSyncTail('tip-v2', scope)).toBeNull()

      // Profile rename invalidates old owner's RAM entry (even RAM-only entries)!
      const localScope = { connectionId: 'local', profile: 'old-prof' }
      saveTranscriptTail('sess-rename', [{ id: 'r1', parts: [{ text: 'hi', type: 'text' }], role: 'user' }] as ChatMessage[], localScope)
      recordLiveBotSyncMessages('sess-rename', localScope, [{ id: 'r1', parts: [{ text: 'hi', type: 'text' }], role: 'user' }] as ChatMessage[])
      expect(getHotBotSyncTail('sess-rename', localScope)).toHaveLength(1)

      migrateTranscriptTailsForProfile('old-prof', 'new-prof')
      expect(getHotBotSyncTail('sess-rename', localScope)).toBeNull()
      expect(getBotSyncStats().trackedOwners).toBeGreaterThanOrEqual(0)
    } finally {
      dispose()
    }
  })
})
