// @vitest-environment jsdom
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import type { ChatMessage } from '@/lib/chat-messages'
import { type BotRosterCanonicalEntry, setBotRosterCanonicalRows } from '@/store/bot-roster-canonical'
import {
  type BotSyncMessagesPage,
  clearBotSyncStore,
  dropBotSyncEntry,
  getBotSyncStats,
  getFreshBotSyncPage,
  getHotBotSyncTail,
  recordLiveBotSyncMessages,
  startBotCanonicalSync
} from '@/store/bot-sync-store'
import { $sessionTiles, clearAllSessionStates, publishSessionState } from '@/store/session-states'
import { clearTranscriptTails, loadTranscriptTail } from '@/store/transcript-tail-cache'

function makeRosterRow(overrides: Partial<BotRosterCanonicalEntry> & { targetProfile: string; canonicalId: string }): BotRosterCanonicalEntry {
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
    session_id: sessionId,
    total_count: count
  } as BotSyncMessagesPage
}

function flushMicrotasks(): Promise<void> {
  return new Promise(resolve => setTimeout(resolve, 0))
}

beforeEach(() => {
  window.localStorage.clear()
  clearBotSyncStore()
  clearTranscriptTails()
  clearAllSessionStates()
  $sessionTiles.set([])
  setBotRosterCanonicalRows([])
})

afterEach(() => {
  clearBotSyncStore()
  clearTranscriptTails()
  clearAllSessionStates()
  $sessionTiles.set([])
  setBotRosterCanonicalRows([])
})

describe('bot-sync-store (Zero-RTT 6-bot local-first sync)', () => {
  it('hydrates all 6 bots at boot with bounded concurrency and serves synchronous 0-RTT RAM tails', async () => {
    const bots = ['default', 'atlas', 'apex', 'forge', 'delta', 'kepler']
    let activeFetches = 0
    let peakConcurrency = 0
    const fetchedIds: string[] = []

    const fetchPage = vi.fn(async (sessionId: string) => {
      activeFetches += 1
      peakConcurrency = Math.max(peakConcurrency, activeFetches)
      fetchedIds.push(sessionId)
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
      setBotRosterCanonicalRows(
        bots.map(bot =>
          makeRosterRow({
            canonicalId: `canon-${bot}`,
            targetProfile: bot
          })
        )
      )

      // Wait for all 6 bounded fetches to drain.
      await vi.waitFor(() => {
        expect(fetchPage).toHaveBeenCalledTimes(6)
      })

      expect(peakConcurrency).toBeLessThanOrEqual(2)
      expect(fetchedIds).toHaveLength(6)

      // Every single bot now has a 60-message hot RAM tail AND durable localStorage tail!
      for (const bot of bots) {
        const scope = { connectionId: 'conn:vps', profile: bot }
        const hot = getHotBotSyncTail(`canon-${bot}`, scope)
        expect(hot).toHaveLength(60)
        expect(loadTranscriptTail(`canon-${bot}`, scope)).toHaveLength(40)

        // Fresh wire page is available for warm-activation fast-path reuse.
        const page = getFreshBotSyncPage(`canon-${bot}`, scope)
        expect(page?.session_id).toBe(`canon-${bot}`)
      }

      // Cross-profile isolation: asking for Kepler's session under Atlas scope returns null.
      expect(getHotBotSyncTail('canon-kepler', { connectionId: 'conn:vps', profile: 'atlas' })).toBeNull()
      expect(getHotBotSyncTail('canon-kepler', { connectionId: 'conn:other', profile: 'kepler' })).toBeNull()
    } finally {
      dispose()
    }
  })

  it('refreshes incrementally on roster watermark advance and invalidates stale wire pages immediately', async () => {
    let clockMs = 10_000
    let callCount = 0

    const fetchPage = vi.fn(async (sessionId: string) => {
      callCount += 1

      return makeWirePage(sessionId, callCount === 1 ? 2 : 4, `v${callCount}`)
    })

    const dispose = startBotCanonicalSync({
      bootDelayMs: 0,
      clock: () => clockMs,
      fetchPage: fetchPage as never
    })

    try {
      const scope = { connectionId: 'conn:vps', profile: 'apex' }

      setBotRosterCanonicalRows([makeRosterRow({ canonicalId: 'canon-apex', messageCount: 2, targetProfile: 'apex' })])
      await vi.waitFor(() => expect(fetchPage).toHaveBeenCalledTimes(1))
      expect(getHotBotSyncTail('canon-apex', scope)).toHaveLength(2)
      expect(getFreshBotSyncPage('canon-apex', scope, { now: clockMs })).not.toBeNull()

      // Same watermark republish -> zero redundant fetches!
      setBotRosterCanonicalRows([makeRosterRow({ canonicalId: 'canon-apex', messageCount: 2, targetProfile: 'apex' })])
      await flushMicrotasks()
      expect(fetchPage).toHaveBeenCalledTimes(1)

      // Watermark advances (new reply arrived on Apex in background!) -> invalidates old page & refreshes!
      clockMs += 1_000
      setBotRosterCanonicalRows([
        makeRosterRow({
          canonicalId: 'canon-apex',
          lastActive: 1_700_000_500,
          messageCount: 4,
          preview: 'deal signed',
          targetProfile: 'apex'
        })
      ])

      await vi.waitFor(() => expect(fetchPage).toHaveBeenCalledTimes(2))
      expect(getHotBotSyncTail('canon-apex', scope)).toHaveLength(4)
      expect(getFreshBotSyncPage('canon-apex', scope, { now: clockMs })?.messages).toHaveLength(4)

      // Past maxAgeMs -> fail-closed returns null so caller fetches fresh.
      expect(getFreshBotSyncPage('canon-apex', scope, { maxAgeMs: 5_000, now: clockMs + 6_000 })).toBeNull()
    } finally {
      dispose()
    }
  })

  it('evicts old rotated tip on compaction lineage rotation so stale tips never paint', async () => {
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

      // Compaction rotates resolvedId tip-v1 -> tip-v2!
      setBotRosterCanonicalRows([
        makeRosterRow({ canonicalId: 'canon-kepler', resolvedId: 'tip-v2', targetProfile: 'kepler' })
      ])

      // Old tip is evicted immediately (both RAM and durable tail cache).
      expect(getHotBotSyncTail('tip-v1', scope)).toBeNull()
      expect(loadTranscriptTail('tip-v1', scope)).toBeNull()

      await vi.waitFor(() => expect(getHotBotSyncTail('tip-v2', scope)).toHaveLength(3))
    } finally {
      dispose()
    }
  })

  it('mirrors live WS session updates straight into RAM with zero REST calls', async () => {
    const fetchPage = vi.fn(async (sessionId: string) => makeWirePage(sessionId, 2, 'initial'))
    const dispose = startBotCanonicalSync({
      bootDelayMs: 0,
      fetchPage: fetchPage as never
    })

    try {
      const scope = { connectionId: 'conn:vps', profile: 'delta' }

      setBotRosterCanonicalRows([makeRosterRow({ canonicalId: 'canon-delta', targetProfile: 'delta' })])
      await vi.waitFor(() => expect(fetchPage).toHaveBeenCalledTimes(1))

      // Open tile for Delta receives a live WS message via publishSessionState.
      $sessionTiles.set([
        {
          ownerRoute: { connectionId: 'conn:vps', profile: 'delta', targetProfile: 'delta' },
          runtimeId: 'rt-delta',
          storedSessionId: 'canon-delta',
          title: 'Bot Chat'
        } as never
      ])

      const liveMsgs = [
        { id: 'u1', parts: [{ text: 'wire status?', type: 'text' }], role: 'user' },
        { id: 'a1', parts: [{ text: 'Mercury balance $2.4M', type: 'text' }], role: 'assistant' }
      ] as ChatMessage[]

      publishSessionState('rt-delta', {
        busy: false,
        messages: liveMsgs,
        storedSessionId: 'canon-delta'
      } as never)

      const hot = getHotBotSyncTail('canon-delta', scope)
      expect(hot).toHaveLength(2)
      const secondPart = hot?.[1]?.parts[0]
      expect((secondPart as { text?: string } | undefined)?.text).toBe('Mercury balance $2.4M')
      // Still only 1 REST call — live WS update did NOT trigger a REST fetch!
      expect(fetchPage).toHaveBeenCalledTimes(1)
      // Live update clears the cached REST wire page so warm activation reconciles fresh if needed.
      expect(getFreshBotSyncPage('canon-delta', scope)).toBeNull()
    } finally {
      dispose()
    }
  })

  it('supports direct recordLiveBotSyncMessages, dropBotSyncEntry, and clearBotSyncStore', () => {
    const scope = { connectionId: 'conn:vps', profile: 'forge' }
    const msgs = [{ id: 'm1', parts: [{ text: 'rig ready', type: 'text' }], role: 'assistant' }] as ChatMessage[]

    recordLiveBotSyncMessages('sess-forge', scope, msgs)
    expect(getHotBotSyncTail('sess-forge', scope)).toHaveLength(1)
    expect(getBotSyncStats().entryCount).toBe(1)

    dropBotSyncEntry('sess-forge', scope)
    expect(getHotBotSyncTail('sess-forge', scope)).toBeNull()
  })
})
