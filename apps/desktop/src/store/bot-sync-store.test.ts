// @vitest-environment jsdom
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import { prefetchLatestSessionTail } from '@/api/sessions'
import type { ChatMessage } from '@/lib/chat-messages'
import { type BotRosterCanonicalEntry, setBotRosterCanonicalRows } from '@/store/bot-roster-canonical'
import {
  type BotSyncMessagesPage,
  clearBotSyncStore,
  dropBotSyncEntry,
  getBotSyncOwnerRoutesForSession,
  getBotSyncStats,
  getHotBotSyncTail,
  recordLiveBotSyncMessages,
  startBotCanonicalSync
} from '@/store/bot-sync-store'
import { $activeSessionId } from '@/store/session'
import { $sessionTiles, clearAllSessionStates, publishSessionState, recordSessionEventScope } from '@/store/session-states'
import { clearTranscriptTailPaging, recordTranscriptTail, transcriptTailState } from '@/store/transcript-tail'
import {
  clearTranscriptTails,
  dropTranscriptTail,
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
  clearTranscriptTailPaging()
  clearAllSessionStates()
  $activeSessionId.set(null)
  $sessionTiles.set([])
  setBotRosterCanonicalRows([])
})

afterEach(() => {
  vi.restoreAllMocks()
  clearBotSyncStore()
  clearTranscriptTails()
  clearTranscriptTailPaging()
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

      // Profile-only drop MUST NOT evict a remote twin carrying an explicit connectionId!
      dropBotSyncEntry('canon-kepler', 'kepler')
      expect(getHotBotSyncTail('canon-kepler', { connectionId: 'conn:vps', profile: 'kepler' })).toHaveLength(60)
      expect(getBotSyncOwnerRoutesForSession('canon-kepler')).toEqual([
        { connectionId: 'conn:vps', profile: 'kepler', targetProfile: 'kepler' }
      ])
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

      setBotRosterCanonicalRows([makeRosterRow({ canonicalId: 'canon-apex', messageCount: 2, targetProfile: 'apex' })])
      await vi.waitFor(() => expect(fetchPage).toHaveBeenCalledTimes(1))
      expect(seenOpts[0]).toEqual({ passive: true })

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

      expect(fetchPage).toHaveBeenCalledTimes(1)

      first.resolve(makeWirePage('canon-apex', 2, 'stale-v1'))
      await vi.waitFor(() => expect(fetchPage).toHaveBeenCalledTimes(2))
      expect(getHotBotSyncTail('canon-apex', scope)).toBeNull()
      expect(seenOpts[1]).toEqual({ fresh: true, passive: true })

      second.resolve(makeWirePage('canon-apex', 4, 'fresh-v2'))
      await vi.waitFor(() => expect(getHotBotSyncTail('canon-apex', scope)).toHaveLength(4))
    } finally {
      dispose()
    }
  })

  it('prevents an in-flight prefetch from resurrecting locally deleted, peer-deleted, removed-owner, or wiped transcripts', async () => {
    const d1 = deferred<BotSyncMessagesPage>()
    const d2 = deferred<BotSyncMessagesPage>()
    const d3 = deferred<BotSyncMessagesPage>()
    const d4 = deferred<BotSyncMessagesPage>()
    const queue = [d1, d2, d3, d4]
    let idx = 0
    const fetchPage = vi.fn(() => queue[idx++].promise)

    const dispose = startBotCanonicalSync({
      bootDelayMs: 0,
      fetchPage: fetchPage as never
    })

    try {
      const scopeA = { connectionId: 'conn:vps', profile: 'atlas' }
      const scopeB = { connectionId: 'conn:vps', profile: 'forge' }
      const scopeC = { connectionId: 'conn:vps', profile: 'apex' }
      const scopeD = { connectionId: 'conn:vps', profile: 'delta' }

      // 1. Local delete mid-flight.
      setBotRosterCanonicalRows([makeRosterRow({ canonicalId: 'canon-atlas', targetProfile: 'atlas' })])
      await vi.waitFor(() => expect(fetchPage).toHaveBeenCalledTimes(1))
      dropBotSyncEntry('canon-atlas', scopeA)
      d1.resolve(makeWirePage('canon-atlas', 3, 'zombie'))
      await flushMicrotasks()
      expect(getHotBotSyncTail('canon-atlas', scopeA)).toBeNull()
      expect(loadTranscriptTail('canon-atlas', scopeA)).toBeNull()

      // 2. Peer-window deletion via StorageEvent mid-flight -> both caches stay empty!
      setBotRosterCanonicalRows([makeRosterRow({ canonicalId: 'canon-forge', targetProfile: 'forge' })])
      await vi.waitFor(() => expect(fetchPage).toHaveBeenCalledTimes(2))
      const forgeKey = `hermes.transcript-tail.v2:${JSON.stringify(['conn:vps', 'forge', 'canon-forge'])}`
      window.dispatchEvent(new StorageEvent('storage', { key: forgeKey, newValue: null }))
      d2.resolve(makeWirePage('canon-forge', 3, 'peer-deleted'))
      await flushMicrotasks()
      expect(getHotBotSyncTail('canon-forge', scopeB)).toBeNull()
      expect(loadTranscriptTail('canon-forge', scopeB)).toBeNull()

      // 3. Roster removes bot (`[]`) mid-flight -> withdrawn owner cannot commit!
      setBotRosterCanonicalRows([makeRosterRow({ canonicalId: 'canon-apex', targetProfile: 'apex' })])
      await vi.waitFor(() => expect(fetchPage).toHaveBeenCalledTimes(3))
      setBotRosterCanonicalRows([])
      d3.resolve(makeWirePage('canon-apex', 3, 'withdrawn'))
      await flushMicrotasks()
      expect(getHotBotSyncTail('canon-apex', scopeC)).toBeNull()
      expect(loadTranscriptTail('canon-apex', scopeC)).toBeNull()

      // 4. Gateway wipe (`clearBotSyncStore`) mid-flight.
      setBotRosterCanonicalRows([makeRosterRow({ canonicalId: 'canon-delta', targetProfile: 'delta' })])
      await vi.waitFor(() => expect(fetchPage).toHaveBeenCalledTimes(4))
      clearBotSyncStore()
      d4.resolve(makeWirePage('canon-delta', 3, 'old-gateway'))
      await flushMicrotasks()
      expect(getHotBotSyncTail('canon-delta', scopeD)).toBeNull()
      expect(loadTranscriptTail('canon-delta', scopeD)).toBeNull()
    } finally {
      dispose()
    }
  })

  it('preserves busy live tails over slower REST prefetches and evicts stale tails on authoritative empty pages', async () => {
    const first = deferred<BotSyncMessagesPage>()
    const second = deferred<BotSyncMessagesPage>()
    let call = 0
    const fetchPage = vi.fn(() => (++call === 1 ? first.promise : second.promise))

    const dispose = startBotCanonicalSync({
      bootDelayMs: 0,
      fetchPage: fetchPage as never
    })

    try {
      const scope = { connectionId: 'conn:vps', profile: 'delta' }

      // Seed an actively busy runtime BEFORE the REST prefetch starts.
      $activeSessionId.set('rt-delta-busy')
      recordSessionEventScope({ connectionId: 'conn:vps', profile: 'delta', session_id: 'rt-delta-busy' })
      const streamingMsgs = [{ id: 'stream-1', parts: [{ text: 'in-progress stream', type: 'text' }], role: 'assistant' }] as ChatMessage[]
      publishSessionState('rt-delta-busy', { busy: true, messages: streamingMsgs, storedSessionId: 'canon-delta' } as never)
      recordLiveBotSyncMessages('canon-delta', scope, streamingMsgs)

      setBotRosterCanonicalRows([makeRosterRow({ canonicalId: 'canon-delta', messageCount: 1, targetProfile: 'delta' })])
      await vi.waitFor(() => expect(fetchPage).toHaveBeenCalledTimes(1))

      // REST resolves with older persisted data while runtime is STILL busy -> live tail MUST win!
      first.resolve(makeWirePage('canon-delta', 4, 'older-rest'))
      await flushMicrotasks()
      expect(getHotBotSyncTail('canon-delta', scope)?.[0]?.id).toBe('stream-1')

      // Runtime settles and turn is rewound to 0 messages -> authoritative empty page evicts BOTH caches!
      publishSessionState('rt-delta-busy', { busy: false, messages: streamingMsgs, storedSessionId: 'canon-delta' } as never)
      saveTranscriptTail('canon-delta', streamingMsgs, scope)
      setBotRosterCanonicalRows([makeRosterRow({ canonicalId: 'canon-delta', messageCount: 0, preview: '', targetProfile: 'delta' })])
      await vi.waitFor(() => expect(fetchPage).toHaveBeenCalledTimes(2))

      second.resolve(makeWirePage('canon-delta', 0, 'empty'))
      await vi.waitFor(() => expect(loadTranscriptTail('canon-delta', scope)).toBeNull())
      expect(getHotBotSyncTail('canon-delta', scope)).toBeNull()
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
      await vi.waitFor(() => expect(getBotSyncStats().entryCount).toBe(2))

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

      publishSessionState('rt-delta-main', { busy: true, messages: toolPending, storedSessionId: 'canon-delta' } as never)
      expect(getHotBotSyncTail('canon-delta', deltaScope)).toHaveLength(1)

      const toolDone = [
        {
          id: 'a-tool',
          parts: [{ args: {}, result: 'exit 0', toolCallId: 'tc-1', toolName: 'terminal', type: 'tool-call' }],
          role: 'assistant'
        }
      ] as unknown as ChatMessage[]

      publishSessionState('rt-delta-main', { busy: true, messages: toolDone, storedSessionId: 'canon-delta' } as never)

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

      const keplerHot = getHotBotSyncTail('canon-kepler', keplerScope)
      expect(keplerHot).toHaveLength(2)
      expect(keplerHot?.[0]?.id).not.toBe('rotated-msg')
    } finally {
      dispose()
    }
  })

  it('preserves unrelated bot RAM tails on peer LRU index updates, signals RAM-only drops, and keeps orderless prefetch side-effect-free', async () => {
    const scopeA = { connectionId: 'conn:vps', profile: 'atlas' }
    const scopeB = { connectionId: 'conn:vps', profile: 'kepler' }
    const msgA = [{ id: 'a1', parts: [{ text: 'chat A', type: 'text' }], role: 'assistant' }] as ChatMessage[]
    const msgB = [{ id: 'b1', parts: [{ text: 'chat B RAM-only', type: 'text' }], role: 'assistant' }] as ChatMessage[]

    // Chat B lives ONLY in RAM (not persisted to durable storage).
    recordLiveBotSyncMessages('sess-b', scopeB, msgB)
    expect(getHotBotSyncTail('sess-b', scopeB)).toHaveLength(1)

    // Peer window saves chat A and rewrites the LRU index -> chat B's hot tail MUST survive!
    saveTranscriptTail('sess-a', msgA, scopeA)
    window.dispatchEvent(new StorageEvent('storage', { key: 'hermes.transcript-tail.v2-index', newValue: '["a"]' }))
    expect(getHotBotSyncTail('sess-b', scopeB)).toHaveLength(1)

    // Peer window drops RAM-only sess-b (not in index) -> broadcast signal invalidates peer RAM!
    dropTranscriptTail('sess-b', scopeB)
    const dropSignal = window.localStorage.getItem('hermes.transcript-tail.v2-drop')
    expect(dropSignal).not.toBeNull()
    // Re-seed RAM to simulate peer renderer receiving the storage event.
    recordLiveBotSyncMessages('sess-b', scopeB, msgB)
    window.dispatchEvent(new StorageEvent('storage', { key: 'hermes.transcript-tail.v2-drop', newValue: dropSignal }))
    expect(getHotBotSyncTail('sess-b', scopeB)).toBeNull()

    // Profile rename invalidates old owner RAM entry.
    const localScope = { connectionId: 'local', profile: 'old-prof' }
    recordLiveBotSyncMessages('sess-rename', localScope, msgA)
    migrateTranscriptTailsForProfile('old-prof', 'new-prof')
    expect(getHotBotSyncTail('sess-rename', localScope)).toBeNull()

    // Production default `prefetchLatestSessionTail` on an orderless backend:
    // returns null, issues 1 request, caches nothing, and leaves foreground pagination cursor untouched!
    const route = { connectionId: 'conn:vps', profile: 'default' }
    recordTranscriptTail(
      'sess-cursor',
      {
        messages: [{ content: 'm', id: 1, role: 'user', timestamp: 1 }],
        pagination: { has_more: true, limit: 40, next_offset: 40, order: 'latest', total: 120 },
        session_id: 'sess-cursor'
      } as never,
      route,
      route
    )
    const cursorBefore = transcriptTailState('sess-cursor', route)

    const prevDesktop = (window as unknown as { hermesDesktop?: unknown }).hermesDesktop
    const apiSpy = vi.fn(async () => ({
      messages: Array.from({ length: 100 }, (_, i) => ({ content: `old-${i}`, id: i + 1, role: 'user', timestamp: i })),
      pagination: { limit: 100, offset: 0, total: 500 },
      session_id: 'sess-cursor'
    }))
    ;(window as unknown as { hermesDesktop?: unknown }).hermesDesktop = { api: apiSpy }

    try {
      const prefetched = await prefetchLatestSessionTail('sess-cursor', route, { passive: true })
      expect(prefetched).toBeNull()
      expect(apiSpy).toHaveBeenCalledTimes(1)
      expect(transcriptTailState('sess-cursor', route)).toEqual(cursorBefore)
    } finally {
      ;(window as unknown as { hermesDesktop?: unknown }).hermesDesktop = prevDesktop
    }
  })
})
