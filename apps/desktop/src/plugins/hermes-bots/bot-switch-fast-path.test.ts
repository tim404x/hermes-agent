// @vitest-environment jsdom
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import { openSession } from '@/app/open-session'
import { clearPerfTraces, getPerfTraces, hashOpaqueBotKey } from '@/lib/perf-trace'
import {
  _resetSessionOwnerHintsForTests,
  setSelectedStoredSessionId,
  setSessionOwnerHint,
  setSessions
} from '@/store/session'
import {
  awaitSessionOpenConfirmation,
  clearSessionOpenConfirmation,
  hasSessionOpenConfirmationHold,
  holdSubmitsUntilConfirmed,
  peekSessionOpenConfirmation,
  type SessionOpenConfirmationVerdict
} from '@/store/session-open-confirmation'
import type * as SessionUnread from '@/store/session-unread'
import type * as SessionUnreadRemote from '@/store/session-unread-remote'
import { makeSessionInfo } from '@/test/session-info'

import type { RosterRow } from './types'

const { ackStoredSessionId, clearUnreadOnOpen, markSessionUnreadFinished } = vi.hoisted(() => ({
  ackStoredSessionId: vi.fn(),
  clearUnreadOnOpen: vi.fn().mockResolvedValue(undefined),
  markSessionUnreadFinished: vi.fn()
}))

vi.mock('@/store/session-unread', async importOriginal => {
  const actual = await importOriginal<typeof SessionUnread>()

  return {
    ...actual,
    ackStoredSessionId,
    markSessionUnreadFinished
  }
})

vi.mock('@/store/session-unread-remote', async importOriginal => {
  const actual = await importOriginal<typeof SessionUnreadRemote>()

  return {
    ...actual,
    clearUnreadOnOpen
  }
})

const { host, queryClient } = await import('@hermes/plugin-sdk')
const { $openBotChat, $pendingBotOpen } = await import('./bot-state')
const { $lastRoster, ROSTER_KEY, ROSTER_SNAPSHOT_FRESH_MAX_AGE_MS, rosterQueryOptions } = await import('./data')
const { advanceRosterRevision, rosterWatermarks } = await import('./remote-roster')
const { bindRosterReads, openRosterBot, trackInboundActivity } = await import('./roster-actions')

function deferred<T = void>() {
  let resolve!: (value: T) => void
  let reject!: (error: Error) => void

  const promise = new Promise<T>((res, rej) => {
    resolve = res
    reject = rej
  })

  return { promise, reject, resolve }
}

const BOT: RosterRow = {
  canonical_session: {
    id: 'bot-root-1',
    last_active: 1_700_000_000,
    preview: 'Latest reply',
    resolved_id: 'bot-tip-1',
    title: 'Bot Chat'
  },
  connectionId: 'vps',
  name: 'neo',
  route: {
    connectionId: 'vps',
    mode: 'remote',
    profile: 'neo',
    targetProfile: 'neo'
  },
  sourceScoped: true,
  targetProfile: 'neo'
}

const BOT_HOLD_SCOPE = { connectionId: 'vps', targetProfile: 'neo' }

const origOpenSession = host.openSession
const origRequestProfile = host.requestProfile
const origFocusOpenWorkspaceSession = host.focusOpenWorkspaceSession
const origProfileRoutes = host.profileRoutes
const origAgents = host.agents
const origNotify = host.notify
const origRequest = host.request
const origHoldSubmits = host.holdSubmitsUntilConfirmed
const origMarkSessionReadConfirmed = host.markSessionReadConfirmed
const origStateConnectionId = host.state.connectionId

function seedFreshCurrentConnectionRoster(profiles: RosterRow[] = [BOT], connId = 'local') {
  queryClient.setQueryData([...ROSTER_KEY, connId], {
    fetchedAt: Date.now(),
    profiles
  })
}

beforeEach(() => {
  vi.clearAllMocks()
  clearPerfTraces()
  rosterWatermarks.clear()
  clearSessionOpenConfirmation()
  _resetSessionOwnerHintsForTests()
  queryClient.clear()
  $openBotChat.set(null)
  $pendingBotOpen.set(null)
  setSelectedStoredSessionId(null)
  setSessions([])
  $lastRoster.set([BOT])
  host.focusOpenWorkspaceSession = vi.fn(() => null) as never
  host.notify = vi.fn() as never
})

afterEach(() => {
  host.openSession = origOpenSession
  host.requestProfile = origRequestProfile
  host.focusOpenWorkspaceSession = origFocusOpenWorkspaceSession
  host.profileRoutes = origProfileRoutes
  host.agents = origAgents
  host.notify = origNotify
  host.request = origRequest
  host.holdSubmitsUntilConfirmed = origHoldSubmits
  host.markSessionReadConfirmed = origMarkSessionReadConfirmed
  ;(host.state as { connectionId: typeof origStateConnectionId }).connectionId = origStateConnectionId
  clearPerfTraces()
  clearSessionOpenConfirmation()
  queryClient.clear()
})

describe('paint-first in-place bot switch fast-path', () => {
  it('paints cached canonical_session provisionally while validating registry in parallel, scopes submit holds, and defers unread ack until confirmed', async () => {
    seedFreshCurrentConnectionRoster([BOT])

    const registryGate = deferred<{ sessions: Array<Record<string, unknown>> }>()
    const openCalls: Array<{ id: string; options: unknown }> = []
    const markReadConfirmed = vi.fn()

    host.markSessionReadConfirmed = markReadConfirmed as never
    host.openSession = vi.fn(async (id: string, options: unknown) => {
      openCalls.push({ id, options })
    }) as never

    host.requestProfile = vi.fn(async (_route: unknown, method: string) => {
      if (method === 'session.list') {
        return registryGate.promise
      }

      return {}
    }) as never

    const flight = openRosterBot(BOT, { intent: 'in-place', label: 'Neo' })

    // Allow paint microtask to run while session.list is STILL pending.
    await Promise.resolve()
    await Promise.resolve()

    // Cached preview painted immediately with `provisional: true` without waiting for session.list!
    expect(openCalls).toHaveLength(1)
    expect(openCalls[0]).toMatchObject({
      id: 'bot-tip-1',
      options: expect.objectContaining({
        awaitHydration: false,
        intent: 'in-place',
        provisional: true,
        workspaceMode: 'bots'
      })
    })

    // Safety: scoped submit confirmation hold is armed AND unread ack / PATCH has NOT fired yet.
    expect(hasSessionOpenConfirmationHold('bot-tip-1', BOT_HOLD_SCOPE)).toBe(true)
    expect(hasSessionOpenConfirmationHold('bot-tip-1', { connectionId: 'other-gw', targetProfile: 'neo' })).toBe(false)
    expect(ackStoredSessionId).not.toHaveBeenCalled()
    expect(markReadConfirmed).not.toHaveBeenCalled()

    const heldSubmit = awaitSessionOpenConfirmation('bot-tip-1', BOT_HOLD_SCOPE)

    // Now registry confirms the same lineage tip.
    registryGate.resolve({
      sessions: [{ id: 'bot-root-1', message_count: 10, resolved_id: 'bot-tip-1', title: 'Bot Chat' }]
    })

    await expect(flight).resolves.toBe(true)
    await expect(heldSubmit).resolves.toEqual({ sessionId: 'bot-tip-1', status: 'confirmed' })
    expect(hasSessionOpenConfirmationHold('bot-tip-1', BOT_HOLD_SCOPE)).toBe(false)

    // Unread ack fires ONLY after confirmation succeeds, with exact owner scope.
    expect(ackStoredSessionId).toHaveBeenCalledWith('bot-tip-1', 'neo')
    expect(markReadConfirmed).toHaveBeenCalledWith('bot-tip-1', { connectionId: 'vps', profile: 'neo' })
    expect($openBotChat.get()).toEqual({
      key: 'vps::neo',
      openedRegistryId: 'bot-root-1',
      openedSessionId: 'bot-tip-1'
    })

    // Correlation trace uses opaque zero-PII botKey and does NOT falsely stamp runtime before runtime binds.
    const traces = getPerfTraces()
    expect(traces).toHaveLength(1)
    expect(traces[0].kind).toBe('bot-switch')
    expect(traces[0].botKey).toBe(hashOpaqueBotKey('vps::neo'))
    expect(traces[0].marks.click).toBeTypeOf('number')
    expect(traces[0].marks.runtime).toBeUndefined()
  })

  it('provisional paint triggers ZERO persisted unread PATCH calls (clearUnreadOnOpen) until confirmed', () => {
    const unreadRow = makeSessionInfo({
      connection_id: 'vps',
      hidden: true,
      id: 'bot-tip-unread',
      profile: 'neo',
      title: 'Bot Chat',
      unread: true
    })
    setSessions([unreadRow])
    setSessionOwnerHint('bot-tip-unread', {
      connectionId: 'vps',
      mode: 'remote',
      profile: 'neo',
      targetProfile: 'neo'
    })

    const gate = deferred<SessionOpenConfirmationVerdict>()
    holdSubmitsUntilConfirmed('bot-tip-unread', gate.promise, BOT_HOLD_SCOPE)

    // Provisional open + selection while confirmation hold is pending: ZERO unread PATCHes!
    openSession(
      'bot-tip-unread',
      vi.fn(),
      'in-place',
      {
        ownerRoute: { connectionId: 'vps', mode: 'remote', profile: 'neo', targetProfile: 'neo' },
        workspaceMode: 'bots'
      },
      { provisional: true }
    )
    setSelectedStoredSessionId('bot-tip-unread')

    expect(clearUnreadOnOpen).not.toHaveBeenCalled()
    expect(ackStoredSessionId).not.toHaveBeenCalled()

    // Once confirmation resolves, confirmed read-ack fires cleanly with owner scope.
    gate.resolve({ sessionId: 'bot-tip-unread', status: 'confirmed' })
    clearSessionOpenConfirmation('bot-tip-unread', BOT_HOLD_SCOPE)
    setSelectedStoredSessionId('bot-tip-unread')

    expect(clearUnreadOnOpen).toHaveBeenCalledWith(
      'bot-tip-unread',
      expect.objectContaining({ connectionId: 'vps', profile: 'neo', targetProfile: 'neo' })
    )
  })

  it('redirects held submits and navigates when registry reports a newer lineage tip', async () => {
    seedFreshCurrentConnectionRoster([BOT])

    const registryGate = deferred<{ sessions: Array<Record<string, unknown>> }>()
    const openedIds: string[] = []

    host.openSession = vi.fn(async (id: string) => {
      openedIds.push(id)
    }) as never

    host.requestProfile = vi.fn(async (_route: unknown, method: string) => {
      if (method === 'session.list') {
        return registryGate.promise
      }

      return {}
    }) as never

    const flight = openRosterBot(BOT, { intent: 'in-place', label: 'Neo' })
    await Promise.resolve()

    expect(openedIds).toEqual(['bot-tip-1'])
    const heldSubmit = awaitSessionOpenConfirmation('bot-tip-1', BOT_HOLD_SCOPE)

    // Compression rotated the lineage tip from bot-tip-1 -> bot-tip-2!
    registryGate.resolve({
      sessions: [{ id: 'bot-root-1', message_count: 14, resolved_id: 'bot-tip-2', title: 'Bot Chat' }]
    })

    await expect(flight).resolves.toBe(true)
    await expect(heldSubmit).resolves.toEqual({ sessionId: 'bot-tip-2', status: 'redirected' })
    expect(openedIds).toEqual(['bot-tip-1', 'bot-tip-2'])
    expect(ackStoredSessionId).toHaveBeenCalledWith('bot-tip-2', 'neo')
    expect(clearUnreadOnOpen).toHaveBeenCalledWith('bot-tip-2', { connectionId: 'vps', profile: 'neo' }, { allowUnlisted: true })
    expect(clearUnreadOnOpen).not.toHaveBeenCalledWith('bot-tip-1', expect.anything(), expect.anything())
    expect($openBotChat.get()?.openedSessionId).toBe('bot-tip-2')
  })

  it('refuses held submits fail-closed, discards perf trace, and never acks unread when registry confirmation fails; registry-first reopen clears the prior failed hold', async () => {
    seedFreshCurrentConnectionRoster([BOT])

    const registryGate = deferred<{ sessions: Array<Record<string, unknown>> }>()
    const consoleError = vi.spyOn(console, 'error').mockImplementation(() => undefined)

    host.openSession = vi.fn(async () => undefined) as never
    host.requestProfile = vi.fn(async (_route: unknown, method: string) => {
      if (method === 'session.list') {
        return registryGate.promise
      }

      return {}
    }) as never

    try {
      const flight = openRosterBot(BOT, { intent: 'in-place', label: 'Neo' })
      await Promise.resolve()

      const heldSubmit = awaitSessionOpenConfirmation('bot-tip-1', BOT_HOLD_SCOPE)

      registryGate.reject(new Error('gateway restarting'))

      await expect(flight).resolves.toBe(false)
      await expect(heldSubmit).resolves.toMatchObject({ status: 'failed' })
      // Subsequent submits stay refused fail-closed until an authoritative reopen clears it.
      await expect(awaitSessionOpenConfirmation('bot-tip-1', BOT_HOLD_SCOPE)).resolves.toMatchObject({
        status: 'failed'
      })
      expect(ackStoredSessionId).not.toHaveBeenCalled()
      expect($openBotChat.get()).toBeNull()
      // Failed open discarded its perf trace.
      expect(getPerfTraces()).toHaveLength(0)

      // Now force a registry-first reopen (stale snapshot) — authoritative confirm MUST clear prior failed hold!
      queryClient.setQueryData([...ROSTER_KEY, 'local'], {
        fetchedAt: Date.now() - ROSTER_SNAPSHOT_FRESH_MAX_AGE_MS - 1_000,
        profiles: [BOT]
      })
      host.requestProfile = vi.fn(async (_route: unknown, method: string) => {
        if (method === 'session.list') {
          return { sessions: [{ id: 'bot-root-1', message_count: 10, resolved_id: 'bot-tip-1', title: 'Bot Chat' }] }
        }

        return {}
      }) as never

      await expect(openRosterBot(BOT, { intent: 'in-place', label: 'Neo' })).resolves.toBe(true)
      expect(hasSessionOpenConfirmationHold('bot-tip-1', BOT_HOLD_SCOPE)).toBe(false)
    } finally {
      consoleError.mockRestore()
    }
  })

  it('BLOCKER #5: empty session.list + root session.info probe reporting newer tip redirects to newTip; probe with NO authoritative tip proof fails closed instead of confirming old-tip', async () => {
    seedFreshCurrentConnectionRoster([BOT])
    const consoleError = vi.spyOn(console, 'error').mockImplementation(() => undefined)

    try {
      // Subcase A: empty session.list + session.info(root) returns authoritative newer tip `resolved_id: 'bot-tip-new'`.
      const openedA: string[] = []
      host.openSession = vi.fn(async (id: string) => {
        openedA.push(id)
      }) as never
      host.requestProfile = vi.fn(async (_route: unknown, method: string) => {
        if (method === 'session.list') {
          return { sessions: [] }
        }

        if (method === 'session.info') {
          return { id: 'bot-root-1', resolved_id: 'bot-tip-new', title: 'Bot Chat' }
        }

        return {}
      }) as never

      const flightA = openRosterBot(BOT, { intent: 'in-place', label: 'Neo' })
      await Promise.resolve()
      const heldA = awaitSessionOpenConfirmation('bot-tip-1', BOT_HOLD_SCOPE)

      await expect(flightA).resolves.toBe(true)
      await expect(heldA).resolves.toEqual({ sessionId: 'bot-tip-new', status: 'redirected' })
      expect(openedA).toEqual(['bot-tip-1', 'bot-tip-new'])
      expect($openBotChat.get()?.openedSessionId).toBe('bot-tip-new')

      // Subcase B: empty session.list + session.info(root) returns ONLY `{ title: 'Bot Chat' }` (NO authoritative tip proof!).
      // MUST fail closed — NEVER confirm stale cached `bot-tip-1`!
      clearSessionOpenConfirmation()
      $openBotChat.set(null)
      ackStoredSessionId.mockClear()

      host.openSession = vi.fn(async () => undefined) as never
      host.requestProfile = vi.fn(async (_route: unknown, method: string) => {
        if (method === 'session.list') {
          return { sessions: [] }
        }

        if (method === 'session.info') {
          return { id: 'bot-root-1', title: 'Bot Chat' }
        }

        return {}
      }) as never

      const flightB = openRosterBot(BOT, { intent: 'in-place', label: 'Neo' })
      await Promise.resolve()
      const heldB = awaitSessionOpenConfirmation('bot-tip-1', BOT_HOLD_SCOPE)

      await expect(flightB).resolves.toBe(false)
      await expect(heldB).resolves.toMatchObject({ status: 'failed' })
      expect(hasSessionOpenConfirmationHold('bot-tip-1', BOT_HOLD_SCOPE)).toBe(true)
      expect(ackStoredSessionId).not.toHaveBeenCalled()
      expect($openBotChat.get()).toBeNull()
    } finally {
      consoleError.mockRestore()
    }
  })

  it('MAJOR #6a: tracks preview-open errors separately from confirmation — retries confirmed open, and reports failure without acking unread if retry also fails', async () => {
    seedFreshCurrentConnectionRoster([BOT])
    const consoleError = vi.spyOn(console, 'error').mockImplementation(() => undefined)

    try {
      // Subcase 1: provisional paint throws, registry confirms same tip -> retries confirmed open & succeeds!
      let calls = 0
      host.openSession = vi.fn(async () => {
        calls += 1

        if (calls === 1) {
          throw new Error('transient provisional open failure')
        }
      }) as never
      host.requestProfile = vi.fn(async (_route: unknown, method: string) => {
        if (method === 'session.list') {
          return { sessions: [{ id: 'bot-root-1', message_count: 5, resolved_id: 'bot-tip-1', title: 'Bot Chat' }] }
        }

        return {}
      }) as never

      await expect(openRosterBot(BOT, { intent: 'in-place', label: 'Neo' })).resolves.toBe(true)
      expect(calls).toBe(2)
      expect(ackStoredSessionId).toHaveBeenCalledWith('bot-tip-1', 'neo')

      // Subcase 2: BOTH provisional paint AND confirmed retry open fail -> MUST report false, zero unread ack, fail-closed hold!
      clearSessionOpenConfirmation()
      $openBotChat.set(null)
      ackStoredSessionId.mockClear()

      host.openSession = vi.fn(async () => {
        throw new Error('hard open failure')
      }) as never

      await expect(openRosterBot(BOT, { intent: 'in-place', label: 'Neo' })).resolves.toBe(false)
      expect(ackStoredSessionId).not.toHaveBeenCalled()
      expect($openBotChat.get()).toBeNull()
      await expect(awaitSessionOpenConfirmation('bot-tip-1', BOT_HOLD_SCOPE)).resolves.toMatchObject({
        status: 'failed'
      })
    } finally {
      consoleError.mockRestore()
    }
  })

  it('MAJOR #6b: focusing a side chat while Bot A validates cancels late redirect, refuses unread ack, does not steal $openBotChat, and keeps old hold guarded', async () => {
    seedFreshCurrentConnectionRoster([BOT])

    const registryGate = deferred<{ sessions: Array<Record<string, unknown>> }>()
    const openedIds: string[] = []

    host.openSession = vi.fn(async (id: string) => {
      openedIds.push(id)
    }) as never
    host.requestProfile = vi.fn(async (_route: unknown, method: string) => {
      if (method === 'session.list') {
        return registryGate.promise
      }

      return {}
    }) as never

    const flight = openRosterBot(BOT, { intent: 'in-place', label: 'Neo' })
    await Promise.resolve()
    await Promise.resolve()
    expect(openedIds).toEqual(['bot-tip-1'])

    // User focuses an unrelated side chat while Bot A's session.list is still in flight!
    setSelectedStoredSessionId('side-chat-99')
    // Clear any unread ack fired for the user's deliberate click on side-chat-99 so we
    // assert Bot A's late validation does NOT ack Bot A's sessions.
    ackStoredSessionId.mockClear()

    // Late validation lands with a redirected tip `bot-tip-2`.
    registryGate.resolve({
      sessions: [{ id: 'bot-root-1', message_count: 14, resolved_id: 'bot-tip-2', title: 'Bot Chat' }]
    })

    await expect(flight).resolves.toBe(false)
    // MUST NOT navigate to bot-tip-2 (no focus steal!), MUST NOT ack unread, MUST NOT reclaim $openBotChat!
    expect(openedIds).toEqual(['bot-tip-1'])
    expect(ackStoredSessionId).not.toHaveBeenCalled()
    expect($openBotChat.get()).toBeNull()
    // Superseded hold stays latched failed/superseded (NOT deleted to unguarded no-hold!).
    expect(hasSessionOpenConfirmationHold('bot-tip-1', BOT_HOLD_SCOPE)).toBe(true)
    expect(peekSessionOpenConfirmation('bot-tip-1', BOT_HOLD_SCOPE)).toMatchObject({
      status: 'failed',
      superseded: true
    })
  })

  it('MAJOR #6c: stays registry-first when holdSubmitsUntilConfirmed is missing, snapshot is for a different connection, or clicked bot is absent from snapshot', async () => {
    // Case 1: missing host.holdSubmitsUntilConfirmed -> stays registry-first!
    seedFreshCurrentConnectionRoster([BOT])
    host.holdSubmitsUntilConfirmed = undefined as never

    const gate1 = deferred<{ sessions: Array<Record<string, unknown>> }>()
    const openSession1 = vi.fn(async () => undefined)
    host.openSession = openSession1 as never
    host.requestProfile = vi.fn(async (_route: unknown, method: string) =>
      method === 'session.list' ? gate1.promise : {}
    ) as never

    const flight1 = openRosterBot(BOT, { intent: 'in-place', label: 'Neo' })
    await Promise.resolve()
    await Promise.resolve()
    expect(openSession1).not.toHaveBeenCalled()

    gate1.resolve({ sessions: [{ id: 'bot-root-1', message_count: 2, resolved_id: 'bot-tip-1', title: 'Bot Chat' }] })
    await expect(flight1).resolves.toBe(true)
    expect(openSession1).toHaveBeenCalledTimes(1)

    // Case 2: cross-connection snapshot (connection A is fresh, active connection is B with no snapshot) -> stays registry-first!
    host.holdSubmitsUntilConfirmed = origHoldSubmits
    queryClient.clear()
    queryClient.setQueryData([...ROSTER_KEY, 'conn-a'], { fetchedAt: Date.now(), profiles: [BOT] })
    ;(host.state as { connectionId: { get: () => string } }).connectionId = { get: () => 'conn-b' }

    const gate2 = deferred<{ sessions: Array<Record<string, unknown>> }>()
    const openSession2 = vi.fn(async () => undefined)
    host.openSession = openSession2 as never
    host.requestProfile = vi.fn(async (_route: unknown, method: string) =>
      method === 'session.list' ? gate2.promise : {}
    ) as never

    const flight2 = openRosterBot(BOT, { intent: 'in-place', label: 'Neo' })
    await Promise.resolve()
    await Promise.resolve()
    expect(openSession2).not.toHaveBeenCalled()

    gate2.resolve({ sessions: [{ id: 'bot-root-1', message_count: 2, resolved_id: 'bot-tip-1', title: 'Bot Chat' }] })
    await expect(flight2).resolves.toBe(true)

    // Case 3: fresh snapshot on current connection, but clicked bot tip does NOT match snapshot -> stays registry-first!
    ;(host.state as { connectionId: typeof origStateConnectionId }).connectionId = origStateConnectionId
    queryClient.clear()
    seedFreshCurrentConnectionRoster([{ ...BOT, canonical_session: { id: 'bot-root-1', resolved_id: 'bot-tip-other' } }])

    const gate3 = deferred<{ sessions: Array<Record<string, unknown>> }>()
    const openSession3 = vi.fn(async () => undefined)
    host.openSession = openSession3 as never
    host.requestProfile = vi.fn(async (_route: unknown, method: string) =>
      method === 'session.list' ? gate3.promise : {}
    ) as never

    const flight3 = openRosterBot(BOT, { intent: 'in-place', label: 'Neo' })
    await Promise.resolve()
    await Promise.resolve()
    expect(openSession3).not.toHaveBeenCalled()

    gate3.resolve({ sessions: [{ id: 'bot-root-1', message_count: 2, resolved_id: 'bot-tip-1', title: 'Bot Chat' }] })
    await expect(flight3).resolves.toBe(true)
  })

  it('stays registry-first when the roster snapshot is stale or intent is tab', async () => {
    queryClient.setQueryData([...ROSTER_KEY, 'local'], {
      fetchedAt: Date.now() - ROSTER_SNAPSHOT_FRESH_MAX_AGE_MS - 1_000,
      profiles: [BOT]
    })

    const registryGate = deferred<{ sessions: Array<Record<string, unknown>> }>()
    const openSessionMock = vi.fn(async () => undefined)
    host.openSession = openSessionMock as never
    host.requestProfile = vi.fn(async (_route: unknown, method: string) => {
      if (method === 'session.list') {
        return registryGate.promise
      }

      return {}
    }) as never

    const flight = openRosterBot(BOT, { intent: 'in-place', label: 'Neo' })
    await Promise.resolve()
    await Promise.resolve()

    // Stale snapshot must NOT paint ahead of session.list.
    expect(openSessionMock).not.toHaveBeenCalled()

    registryGate.resolve({
      sessions: [{ id: 'bot-root-1', message_count: 5, resolved_id: 'bot-tip-1', title: 'Bot Chat' }]
    })

    await expect(flight).resolves.toBe(true)
    expect(openSessionMock).toHaveBeenCalledTimes(1)
  })

  it('BLOCKER #3: real #/<id> hash changes during normal in-place bot switch AND replacement-tip navigation do NOT self-cancel the guard', async () => {
    seedFreshCurrentConnectionRoster([BOT])
    window.location.hash = '#/previous-chat'

    const registryGate1 = deferred<{ sessions: Array<Record<string, unknown>> }>()

    host.openSession = vi.fn(async (id: string) => {
      // Simulate real HashRouter emitting `#/<id>` (per routes.ts SESSION_ROUTE_PREFIX = '/')
      window.location.hash = `#/${encodeURIComponent(id)}`
      window.dispatchEvent(new HashChangeEvent('hashchange'))
      setSelectedStoredSessionId(id)
    }) as never

    host.requestProfile = vi.fn(async (_route: unknown, method: string) =>
      method === 'session.list' ? registryGate1.promise : {}
    ) as never

    // Case A: normal in-place bot switch onto `#/bot-tip-1` -> MUST NOT self-cancel!
    const flight1 = openRosterBot(BOT, { intent: 'in-place', label: 'Neo' })
    await Promise.resolve()
    await Promise.resolve()

    expect(window.location.hash).toBe('#/bot-tip-1')
    const held1 = awaitSessionOpenConfirmation('bot-tip-1', BOT_HOLD_SCOPE)

    registryGate1.resolve({
      sessions: [{ id: 'bot-root-1', message_count: 10, resolved_id: 'bot-tip-1', title: 'Bot Chat' }]
    })

    await expect(flight1).resolves.toBe(true)
    await expect(held1).resolves.toEqual({ sessionId: 'bot-tip-1', status: 'confirmed' })
    expect($openBotChat.get()?.openedSessionId).toBe('bot-tip-1')

    // Case B: registry discovers replacement tip `bot-tip-2` and focuses `#/bot-tip-2` -> MUST NOT self-cancel!
    clearSessionOpenConfirmation()
    $openBotChat.set(null)
    window.location.hash = '#/other-chat'

    const registryGate2 = deferred<{ sessions: Array<Record<string, unknown>> }>()
    host.requestProfile = vi.fn(async (_route: unknown, method: string) =>
      method === 'session.list' ? registryGate2.promise : {}
    ) as never

    const flight2 = openRosterBot(BOT, { intent: 'in-place', label: 'Neo' })
    await Promise.resolve()
    await Promise.resolve()

    const held2 = awaitSessionOpenConfirmation('bot-tip-1', BOT_HOLD_SCOPE)

    registryGate2.resolve({
      sessions: [{ id: 'bot-root-1', message_count: 16, resolved_id: 'bot-tip-2', title: 'Bot Chat' }]
    })

    await expect(flight2).resolves.toBe(true)
    await expect(held2).resolves.toEqual({ sessionId: 'bot-tip-2', status: 'redirected' })
    expect(window.location.hash).toBe('#/bot-tip-2')
    expect($openBotChat.get()?.openedSessionId).toBe('bot-tip-2')

    // Clean up hash for subsequent tests.
    window.location.hash = ''
  })

  it('BLOCKER #4: root-only probe on registry-first reopen never clears a failed hold, and fronting an existing tile keeps its active/failed hold until registry confirms with writableTipProven', async () => {
    const consoleError = vi.spyOn(console, 'error').mockImplementation(() => undefined)

    try {
      // Seed a latched failed confirmation hold on `bot-tip-1`.
      const failedGate = deferred<SessionOpenConfirmationVerdict>()
      holdSubmitsUntilConfirmed('bot-tip-1', failedGate.promise, BOT_HOLD_SCOPE)
      failedGate.resolve({ reason: 'prior confirmation failed', status: 'failed' })
      await failedGate.promise
      expect(hasSessionOpenConfirmationHold('bot-tip-1', BOT_HOLD_SCOPE)).toBe(true)

      // Subcase 1: Registry-first reopen (stale snapshot) receives empty session.list + root-only session.info (NO tip proof).
      // MUST fail closed and MUST NOT clear the failed hold!
      queryClient.setQueryData([...ROSTER_KEY, 'local'], {
        fetchedAt: Date.now() - ROSTER_SNAPSHOT_FRESH_MAX_AGE_MS - 1_000,
        profiles: [BOT]
      })
      const openMock = vi.fn(async () => undefined)
      host.openSession = openMock as never
      host.requestProfile = vi.fn(async (_route: unknown, method: string) => {
        if (method === 'session.list') {
          return { sessions: [] }
        }

        if (method === 'session.info') {
          return { id: 'bot-root-1', title: 'Bot Chat' }
        }

        return {}
      }) as never

      await expect(openRosterBot(BOT, { intent: 'in-place', label: 'Neo' })).resolves.toBe(false)
      expect(openMock).not.toHaveBeenCalled()
      expect(hasSessionOpenConfirmationHold('bot-tip-1', BOT_HOLD_SCOPE)).toBe(true)

      // Subcase 2: Fronting an already-open tile (`focusExistingBotTab`) while a failed hold is latched.
      // MUST keep the hold armed while `refreshOpenBotChat` is pending or returns an unproven root-only probe,
      // and clear it ONLY once `refreshOpenBotChat` authoritatively confirms with `writableTipProven`!
      setSelectedStoredSessionId('bot-tip-1')
      host.focusOpenWorkspaceSession = vi.fn(() => 'bot-tip-1') as never

      // 2a: Pending registry validation -> hold MUST remain armed synchronously after fronting!
      const refreshGate1 = deferred<{ sessions: Array<Record<string, unknown>> }>()
      host.requestProfile = vi.fn(async (_route: unknown, method: string) => {
        if (method === 'session.list') {
          return refreshGate1.promise
        }

        if (method === 'session.info') {
          return { id: 'bot-root-1', title: 'Bot Chat' }
        }

        return {}
      }) as never

      clearUnreadOnOpen.mockClear()
      await expect(openRosterBot(BOT, { intent: 'in-place', label: 'Neo' })).resolves.toBe(true)
      // Hold was NOT cleared prematurely before registry confirmation!
      expect(hasSessionOpenConfirmationHold('bot-tip-1', BOT_HOLD_SCOPE)).toBe(true)
      expect(clearUnreadOnOpen).not.toHaveBeenCalled()

      // Resolve with empty session.list -> falls back to root-only session.info (writableTipProven: false) -> hold STILL armed!
      refreshGate1.resolve({ sessions: [] })
      for (let i = 0; i < 6; i += 1) {
        await Promise.resolve()
      }
      expect(hasSessionOpenConfirmationHold('bot-tip-1', BOT_HOLD_SCOPE)).toBe(true)
      expect(clearUnreadOnOpen).not.toHaveBeenCalled()

      // 2b: Authoritative registry confirmation (`session.list` proves writable tip) -> NOW clears the hold and persists the read!
      const refreshGate2 = deferred<{ sessions: Array<Record<string, unknown>> }>()
      host.requestProfile = vi.fn(async (_route: unknown, method: string) =>
        method === 'session.list' ? refreshGate2.promise : {}
      ) as never

      await expect(openRosterBot(BOT, { intent: 'in-place', label: 'Neo' })).resolves.toBe(true)
      expect(hasSessionOpenConfirmationHold('bot-tip-1', BOT_HOLD_SCOPE)).toBe(true)
      expect(clearUnreadOnOpen).not.toHaveBeenCalled()

      refreshGate2.resolve({
        sessions: [{ id: 'bot-root-1', message_count: 10, resolved_id: 'bot-tip-1', title: 'Bot Chat' }]
      })
      for (let i = 0; i < 8; i += 1) {
        await Promise.resolve()
      }
      expect(hasSessionOpenConfirmationHold('bot-tip-1', BOT_HOLD_SCOPE)).toBe(false)
      expect(clearUnreadOnOpen).toHaveBeenCalledWith(
        'bot-tip-1',
        { connectionId: 'vps', profile: 'neo' },
        { allowUnlisted: true }
      )
      expect(clearUnreadOnOpen).toHaveBeenCalledWith(
        'bot-root-1',
        { connectionId: 'vps', profile: 'neo' },
        { allowUnlisted: true }
      )
    } finally {
      consoleError.mockRestore()
    }
  })

  it('BLOCKER #5: markSessionReadConfirmed passes exact (connectionId, profile) owner scope so hidden B/X never targets listed A/X', () => {
    host.markSessionReadConfirmed?.('shared-id-x', { connectionId: 'gw-B', profile: 'neo' })

    expect(clearUnreadOnOpen).toHaveBeenCalledWith(
      'shared-id-x',
      { connectionId: 'gw-B', profile: 'neo' },
      { allowUnlisted: true }
    )
  })

  it('refuses SDK markSessionReadConfirmed while a confirmation hold is pending, failed, or latched redirected (including connection-only scopes)', async () => {
    const gate = deferred<{ sessionId: string; status: 'redirected' }>()
    holdSubmitsUntilConfirmed('held-preview', gate.promise, { connectionId: 'gw-B', targetProfile: 'neo' })

    host.markSessionReadConfirmed?.('held-preview', { connectionId: 'gw-B', profile: 'neo' })
    host.markSessionReadConfirmed?.('held-preview', { connectionId: 'gw-B' })
    expect(clearUnreadOnOpen).not.toHaveBeenCalled()

    gate.resolve({ sessionId: 'new-tip', status: 'redirected' })
    await Promise.resolve()
    host.markSessionReadConfirmed?.('held-preview', { connectionId: 'gw-B', profile: 'neo' })
    host.markSessionReadConfirmed?.('held-preview', { connectionId: 'gw-B' })
    expect(clearUnreadOnOpen).not.toHaveBeenCalled()
  })

  it('narrows SDK connection-only markSessionReadConfirmed using a unique unlisted owner hint instead of defaulting to default', () => {
    setSessionOwnerHint('unlisted-neo-x', {
      connectionId: 'gw-B',
      mode: 'remote',
      profile: 'neo',
      targetProfile: 'neo'
    })

    host.markSessionReadConfirmed?.('unlisted-neo-x', { connectionId: 'gw-B' })

    expect(clearUnreadOnOpen).toHaveBeenCalledTimes(1)
    expect(clearUnreadOnOpen).toHaveBeenCalledWith(
      'unlisted-neo-x',
      { connectionId: 'gw-B', profile: 'neo', targetProfile: 'neo' },
      { allowUnlisted: true }
    )
  })

  it('never rehydrates canonical_session or route from a mismatched SSH-aliased targetProfile in $lastRoster', async () => {
    const focusSpy = vi.fn().mockReturnValue('aliased-wrong-tip')
    const markReadSpy = vi.fn()
    host.focusOpenWorkspaceSession = focusSpy as never
    host.markSessionReadConfirmed = markReadSpy as never
    host.requestProfile = vi.fn(async () => ({
      sessions: [{ id: 'actual-root', resolved_id: 'actual-tip', title: 'Bot Chat' }]
    })) as never

    $lastRoster.set([
      {
        canonical_session: { id: 'aliased-wrong-root', resolved_id: 'aliased-wrong-tip' },
        connectionId: 'remote',
        connectionKind: 'ssh',
        last_session: { id: 'aliased-wrong-last', last_active: 99 },
        name: 'alpha',
        route: {
          connectionId: 'remote',
          mode: 'remote',
          profile: 'alpha',
          targetProfile: 'different-backend-profile'
        },
        sourceScoped: true,
        targetProfile: 'different-backend-profile'
      }
    ])

    const inputBotFromSidebar: RosterRow = {
      connectionId: 'remote',
      connectionKind: 'ssh',
      connectionLabel: 'Remote',
      name: 'alpha',
      sourceScoped: true,
      targetProfile: 'actual-alpha'
    }

    await openRosterBot(inputBotFromSidebar, { intent: 'in-place', label: 'Alpha' })

    expect(focusSpy).not.toHaveBeenCalledWith(
      expect.anything(),
      expect.anything(),
      expect.arrayContaining(['aliased-wrong-tip'])
    )
    expect(markReadSpy).not.toHaveBeenCalledWith('aliased-wrong-tip', expect.anything())
    expect(markReadSpy).not.toHaveBeenCalledWith(
      expect.anything(),
      expect.objectContaining({ profile: 'different-backend-profile' })
    )
  })

  it('never rehydrates canonical_session from a remote row with unproven targetProfile or an unscoped SSH inputBot', async () => {
    const focusSpy = vi.fn().mockReturnValue('unproven-tip')
    const markReadSpy = vi.fn()
    host.focusOpenWorkspaceSession = focusSpy as never
    host.markSessionReadConfirmed = markReadSpy as never
    host.requestProfile = vi.fn(async () => ({
      sessions: [{ id: 'actual-root', resolved_id: 'actual-tip', title: 'Bot Chat' }]
    })) as never

    // Case 1: remote roster row omits targetProfile and route.targetProfile -> unproven owner.
    $lastRoster.set([
      {
        canonical_session: { id: 'unproven-root', resolved_id: 'unproven-tip' },
        connectionId: 'remote',
        name: 'alpha',
        sourceScoped: true
      }
    ])

    await openRosterBot(
      {
        connectionId: 'remote',
        connectionKind: 'ssh',
        connectionLabel: 'Remote',
        name: 'alpha',
        sourceScoped: true,
        targetProfile: 'actual-alpha'
      },
      { intent: 'in-place', label: 'Alpha' }
    )

    expect(focusSpy).not.toHaveBeenCalledWith(
      expect.anything(),
      expect.anything(),
      expect.arrayContaining(['unproven-tip'])
    )
    expect(markReadSpy).not.toHaveBeenCalledWith('unproven-tip', expect.anything())

    // Case 2: non-local inputBot with missing connectionId (SimplifiedBotChatRow agent.connectionId=null)
    // must NOT fall into local hydration and inherit an unscoped roster row.
    focusSpy.mockClear()
    markReadSpy.mockClear()
    focusSpy.mockReturnValue('unscoped-tip')

    $lastRoster.set([
      {
        canonical_session: { id: 'unscoped-root', resolved_id: 'unscoped-tip' },
        name: 'alpha',
        targetProfile: 'actual-alpha'
      }
    ])

    await openRosterBot(
      {
        connectionId: undefined,
        connectionKind: 'ssh',
        connectionLabel: 'Remote',
        name: 'alpha',
        sourceScoped: false,
        targetProfile: 'actual-alpha'
      },
      { intent: 'in-place', label: 'Alpha' }
    )

    expect(focusSpy).not.toHaveBeenCalledWith(
      expect.anything(),
      expect.anything(),
      expect.arrayContaining(['unscoped-tip'])
    )
    expect(markReadSpy).not.toHaveBeenCalledWith('unscoped-tip', expect.anything())

    // Case 3: an owner_removed roster row (sourceScoped: true with no connectionId)
    // must NOT be treated as a local match when opening a local bot.
    focusSpy.mockClear()
    markReadSpy.mockClear()
    focusSpy.mockReturnValue('ownerless-tip')

    $lastRoster.set([
      {
        canonical_session: { id: 'ownerless-root', resolved_id: 'ownerless-tip' },
        name: 'home',
        sourceScoped: true,
        targetProfile: 'home'
      }
    ])

    await openRosterBot(
      {
        connectionId: 'local',
        connectionKind: 'local',
        name: 'home',
        sourceScoped: true,
        targetProfile: 'home'
      },
      { intent: 'in-place', label: 'Home' }
    )

    expect(focusSpy).not.toHaveBeenCalledWith(
      expect.anything(),
      expect.anything(),
      expect.arrayContaining(['ownerless-tip'])
    )
    expect(markReadSpy).not.toHaveBeenCalledWith('ownerless-tip', expect.anything())
  })

  it('hydrates canonical_session when an exact-owner remote row matches both connectionId and targetProfile', async () => {
    const focusSpy = vi.fn().mockReturnValue('exact-alpha-tip')
    const markReadSpy = vi.fn()
    host.focusOpenWorkspaceSession = focusSpy as never
    host.markSessionReadConfirmed = markReadSpy as never
    host.requestProfile = vi.fn(async () => ({
      sessions: [{ id: 'exact-alpha-root', resolved_id: 'exact-alpha-tip', title: 'Bot Chat' }]
    })) as never

    $lastRoster.set([
      {
        canonical_session: { id: 'wrong-alpha-root', resolved_id: 'wrong-alpha-tip' },
        connectionId: 'remote',
        connectionKind: 'ssh',
        name: 'alpha',
        sourceScoped: true,
        targetProfile: 'other-backend-profile'
      },
      {
        canonical_session: { id: 'exact-alpha-root', resolved_id: 'exact-alpha-tip' },
        connectionId: 'remote',
        connectionKind: 'ssh',
        name: 'alpha',
        sourceScoped: true,
        targetProfile: 'actual-alpha'
      }
    ])

    const ok = await openRosterBot(
      {
        connectionId: 'remote',
        connectionKind: 'ssh',
        connectionLabel: 'Remote',
        name: 'alpha',
        sourceScoped: true,
        targetProfile: 'actual-alpha'
      },
      { intent: 'in-place', label: 'Alpha' }
    )

    expect(ok).toBe(true)
    expect(focusSpy).toHaveBeenCalledWith(
      expect.anything(),
      expect.anything(),
      expect.arrayContaining(['exact-alpha-tip'])
    )
    expect(markReadSpy).toHaveBeenCalledWith('exact-alpha-tip', {
      connectionId: 'remote',
      profile: 'actual-alpha'
    })
  })

  it('reconciles between-poll reply watermarks on paint-first open without firing false unread on leave, and leaves watermarks untouched when superseded', async () => {
    const remoteBot: RosterRow = {
      ...BOT,
      canonical_session: {
        id: 'bot-root-1',
        last_active: 100,
        message_count: 2,
        preview: 'Old reply',
        resolved_id: 'bot-tip-1',
        title: 'Bot Chat'
      },
      remoteSource: true,
      sourceReachable: true
    }
    $lastRoster.set([remoteBot])
    seedFreshCurrentConnectionRoster([remoteBot])
    const stop = bindRosterReads()

    try {
      trackInboundActivity([{ ...remoteBot, rosterRevision: advanceRosterRevision() }])
      expect(markSessionUnreadFinished).not.toHaveBeenCalled()

      host.openSession = vi.fn(async () => undefined) as never
      host.requestProfile = vi.fn(async (_route: unknown, method: string) => {
        if (method === 'profiles.list') {
          return {
            profiles: [
              {
                name: 'neo',
                canonical_session: {
                  id: 'bot-root-1',
                  last_active: 200,
                  message_count: 4,
                  resolved_id: 'bot-tip-1',
                  title: 'Bot Chat'
                }
              }
            ]
          }
        }

        if (method === 'session.list') {
          return {
            sessions: [{ id: 'bot-root-1', message_count: 4, resolved_id: 'bot-tip-1', title: 'Bot Chat' }]
          }
        }

        return {}
      }) as never

      await expect(openRosterBot(remoteBot, { intent: 'in-place', label: 'Neo' })).resolves.toBe(true)

      setSelectedStoredSessionId('other-chat')
      markSessionUnreadFinished.mockClear()

      trackInboundActivity([
        {
          ...remoteBot,
          canonical_session: {
            id: 'bot-root-1',
            last_active: 200,
            message_count: 4,
            preview: 'Reply already read',
            resolved_id: 'bot-tip-1',
            title: 'Bot Chat'
          },
          rosterRevision: advanceRosterRevision()
        }
      ])

      expect(markSessionUnreadFinished).not.toHaveBeenCalled()

      // Negative control: superseded paint-first open must NOT advance watermark.
      const listGate = deferred<{ sessions: Array<Record<string, unknown>> }>()
      host.requestProfile = vi.fn(async (_route: unknown, method: string) => {
        if (method === 'profiles.list') {
          return {
            profiles: [
              {
                name: 'neo',
                canonical_session: {
                  id: 'bot-root-1',
                  last_active: 300,
                  message_count: 6,
                  resolved_id: 'bot-tip-1',
                  title: 'Bot Chat'
                }
              }
            ]
          }
        }

        if (method === 'session.list') {
          return listGate.promise
        }

        return {}
      }) as never

      const supersededFlight = openRosterBot(remoteBot, { intent: 'in-place', label: 'Neo' })
      setSelectedStoredSessionId('side-chat-supersede')
      listGate.resolve({
        sessions: [{ id: 'bot-root-1', message_count: 6, resolved_id: 'bot-tip-1', title: 'Bot Chat' }]
      })
      await expect(supersededFlight).resolves.toBe(false)
      expect(rosterWatermarks.get('vps::neo')?.canonical?.count).toBe(4)
    } finally {
      stop()
    }
  })

  it('does not advance unread watermark when late paint-first readThrough settles after a side-chat focus shift without a generation bump', async () => {
    const flushAsync = () => new Promise<void>(resolve => setTimeout(resolve, 0))
    const remoteBot: RosterRow = {
      ...BOT,
      canonical_session: {
        id: 'bot-root-1',
        last_active: 100,
        message_count: 2,
        preview: 'Old reply',
        resolved_id: 'bot-tip-1',
        title: 'Bot Chat'
      },
      remoteSource: true,
      sourceReachable: true
    }
    $lastRoster.set([remoteBot])
    seedFreshCurrentConnectionRoster([remoteBot])
    const stop = bindRosterReads()

    try {
      trackInboundActivity([{ ...remoteBot, rosterRevision: advanceRosterRevision() }])
      expect(rosterWatermarks.get('vps::neo')?.canonical?.count).toBe(2)
      expect(markSessionUnreadFinished).not.toHaveBeenCalled()

      // Seed matching Neo owner hints on BOTH the canonical Bot Chat and the side chat so
      // `focusedSessionOwner` matches throughout and ONLY `navGuard`'s monotonic focus check
      // (`openingStillCurrent()`) blocks the late watermark advance.
      setSessionOwnerHint('bot-tip-1', {
        connectionId: 'vps',
        mode: 'remote',
        profile: 'neo',
        targetProfile: 'neo'
      })
      setSessionOwnerHint('side-chat-initial', {
        connectionId: 'vps',
        mode: 'remote',
        profile: 'neo',
        targetProfile: 'neo'
      })

      // Start focused on an existing side chat, focus target on open, then return to that same side chat
      // and bounce back to bot-tip-1 without a generation bump.
      setSelectedStoredSessionId('side-chat-initial')
      const profilesGate = deferred<Record<string, unknown>>()
      let profilesCalls = 0
      host.openSession = vi.fn(async (id: string) => {
        setSelectedStoredSessionId(id)
      }) as never
      host.requestProfile = vi.fn(async (_route: unknown, method: string) => {
        if (method === 'profiles.list') {
          profilesCalls += 1
          return profilesGate.promise
        }

        if (method === 'session.list') {
          return {
            sessions: [{ id: 'bot-root-1', message_count: 2, resolved_id: 'bot-tip-1', title: 'Bot Chat' }]
          }
        }

        return {}
      }) as never

      // session.list confirms quickly while profiles.list readThrough is still pending.
      await expect(openRosterBot(remoteBot, { intent: 'in-place', label: 'Neo' })).resolves.toBe(true)
      expect(profilesCalls).toBe(1)

      // User shifts focus back to the prior side chat WITHOUT bumping bot-open generation before readThrough settles.
      setSelectedStoredSessionId('side-chat-initial')
      // Even if focus later returns to the bot's tab without a new openRosterBot generation bump,
      // the navigation guard must remain monotonically invalidated.
      setSelectedStoredSessionId('bot-tip-1')

      profilesGate.resolve({
        profiles: [
          {
            name: 'neo',
            canonical_session: {
              id: 'bot-root-1',
              last_active: 200,
              message_count: 4,
              resolved_id: 'bot-tip-1',
              title: 'Bot Chat'
            }
          }
        ]
      })

      await flushAsync()

      // Watermark MUST remain at 2 so the unseen reply (count: 4) is NOT wiped.
      expect(rosterWatermarks.get('vps::neo')?.canonical?.count).toBe(2)

      setSelectedStoredSessionId('side-chat-initial')
      markSessionUnreadFinished.mockClear()
      trackInboundActivity([
        {
          ...remoteBot,
          canonical_session: {
            id: 'bot-root-1',
            last_active: 200,
            message_count: 4,
            preview: 'Unseen reply',
            resolved_id: 'bot-tip-1',
            title: 'Bot Chat'
          },
          rosterRevision: advanceRosterRevision()
        }
      ])

      expect(markSessionUnreadFinished).toHaveBeenCalledTimes(1)
    } finally {
      stop()
    }
  })

  it('reconciles late paint-first readThrough only while target focus, hash, claim, and confirmed tip remain intact', async () => {
    const flushAsync = () => new Promise<void>(resolve => setTimeout(resolve, 0))
    const remoteBot: RosterRow = {
      ...BOT,
      canonical_session: {
        id: 'bot-root-1',
        last_active: 100,
        message_count: 2,
        preview: 'Old reply',
        resolved_id: 'bot-tip-1',
        title: 'Bot Chat'
      },
      remoteSource: true,
      sourceReachable: true
    }
    $lastRoster.set([remoteBot])
    seedFreshCurrentConnectionRoster([remoteBot])
    const stop = bindRosterReads()
    const origHash = window.location.hash

    try {
      trackInboundActivity([{ ...remoteBot, rosterRevision: advanceRosterRevision() }])
      expect(rosterWatermarks.get('vps::neo')?.canonical?.count).toBe(2)

      // Positive control: matching owner + target focus stays intact while late readThrough settles.
      setSessionOwnerHint('bot-tip-1', {
        connectionId: 'vps',
        mode: 'remote',
        profile: 'neo',
        targetProfile: 'neo'
      })
      const profilesGate1 = deferred<Record<string, unknown>>()
      host.openSession = vi.fn(async (id: string) => {
        setSelectedStoredSessionId(id)
      }) as never
      host.requestProfile = vi.fn(async (_route: unknown, method: string) => {
        if (method === 'profiles.list') {
          return profilesGate1.promise
        }

        if (method === 'session.list') {
          return {
            sessions: [{ id: 'bot-root-1', message_count: 2, resolved_id: 'bot-tip-1', title: 'Bot Chat' }]
          }
        }

        return {}
      }) as never

      await expect(openRosterBot(remoteBot, { intent: 'in-place', label: 'Neo' })).resolves.toBe(true)

      profilesGate1.resolve({
        profiles: [
          {
            name: 'neo',
            canonical_session: {
              id: 'bot-root-1',
              last_active: 200,
              message_count: 4,
              resolved_id: 'bot-tip-1',
              title: 'Bot Chat'
            }
          }
        ]
      })

      await flushAsync()
      expect(rosterWatermarks.get('vps::neo')?.canonical?.count).toBe(4)

      // Negative control 1: hash route navigation away without a generation bump blocks late observation.
      const profilesGate2 = deferred<Record<string, unknown>>()
      host.requestProfile = vi.fn(async (_route: unknown, method: string) => {
        if (method === 'profiles.list') {
          return profilesGate2.promise
        }

        if (method === 'session.list') {
          return {
            sessions: [{ id: 'bot-root-1', message_count: 4, resolved_id: 'bot-tip-1', title: 'Bot Chat' }]
          }
        }

        return {}
      }) as never

      await expect(openRosterBot(remoteBot, { intent: 'in-place', label: 'Neo' })).resolves.toBe(true)
      window.location.hash = '#/settings'
      window.dispatchEvent(new HashChangeEvent('hashchange'))

      profilesGate2.resolve({
        profiles: [
          {
            name: 'neo',
            canonical_session: {
              id: 'bot-root-1',
              last_active: 300,
              message_count: 6,
              resolved_id: 'bot-tip-1',
              title: 'Bot Chat'
            }
          }
        ]
      })

      await flushAsync()
      expect(rosterWatermarks.get('vps::neo')?.canonical?.count).toBe(4)

      // Negative control 2: $openBotChat claim dropped and restored as a new object without a generation bump.
      window.location.hash = origHash
      const profilesGate3 = deferred<Record<string, unknown>>()
      host.requestProfile = vi.fn(async (_route: unknown, method: string) => {
        if (method === 'profiles.list') {
          return profilesGate3.promise
        }

        if (method === 'session.list') {
          return {
            sessions: [{ id: 'bot-root-1', message_count: 4, resolved_id: 'bot-tip-1', title: 'Bot Chat' }]
          }
        }

        return {}
      }) as never

      await expect(openRosterBot(remoteBot, { intent: 'in-place', label: 'Neo' })).resolves.toBe(true)
      const previousClaim = $openBotChat.get()!
      $openBotChat.set(null)
      $openBotChat.set({ ...previousClaim })

      profilesGate3.resolve({
        profiles: [
          {
            name: 'neo',
            canonical_session: {
              id: 'bot-root-1',
              last_active: 350,
              message_count: 7,
              resolved_id: 'bot-tip-1',
              title: 'Bot Chat'
            }
          }
        ]
      })

      await flushAsync()
      expect(rosterWatermarks.get('vps::neo')?.canonical?.count).toBe(4)

      // Negative control 3: unchanged unrelated initial focus (openSession never moved focus to target).
      setSelectedStoredSessionId('unrelated-side-chat')
      const profilesGate4 = deferred<Record<string, unknown>>()
      host.openSession = vi.fn(async () => undefined) as never
      host.requestProfile = vi.fn(async (_route: unknown, method: string) => {
        if (method === 'profiles.list') {
          return profilesGate4.promise
        }

        if (method === 'session.list') {
          return {
            sessions: [{ id: 'bot-root-1', message_count: 4, resolved_id: 'bot-tip-1', title: 'Bot Chat' }]
          }
        }

        return {}
      }) as never

      await expect(openRosterBot(remoteBot, { intent: 'in-place', label: 'Neo' })).resolves.toBe(true)
      profilesGate4.resolve({
        profiles: [
          {
            name: 'neo',
            canonical_session: {
              id: 'bot-root-1',
              last_active: 380,
              message_count: 8,
              resolved_id: 'bot-tip-1',
              title: 'Bot Chat'
            }
          }
        ]
      })

      await flushAsync()
      expect(rosterWatermarks.get('vps::neo')?.canonical?.count).toBe(4)

      // Negative control 4: redirected lineage tip (bot-tip-1 -> bot-tip-2) retires stale preview id bot-tip-1.
      // Seed matching Neo owner hints on BOTH ids and bounce back to bot-tip-2 after visiting stale bot-tip-1
      // so ONLY `navGuard.restrictAllowedIds` latching `navigatedAway = true` blocks the late observation.
      setSessionOwnerHint('bot-tip-1', {
        connectionId: 'vps',
        mode: 'remote',
        profile: 'neo',
        targetProfile: 'neo'
      })
      setSessionOwnerHint('bot-tip-2', {
        connectionId: 'vps',
        mode: 'remote',
        profile: 'neo',
        targetProfile: 'neo'
      })
      setSelectedStoredSessionId(null)
      const profilesGate5 = deferred<Record<string, unknown>>()
      host.openSession = vi.fn(async (id: string) => {
        setSelectedStoredSessionId(id)
      }) as never
      host.requestProfile = vi.fn(async (_route: unknown, method: string) => {
        if (method === 'profiles.list') {
          return profilesGate5.promise
        }

        if (method === 'session.list') {
          return {
            sessions: [{ id: 'bot-root-1', message_count: 4, resolved_id: 'bot-tip-2', title: 'Bot Chat' }]
          }
        }

        return {}
      }) as never

      await expect(openRosterBot(remoteBot, { intent: 'in-place', label: 'Neo' })).resolves.toBe(true)
      // Focus visits the retired provisional preview id, then bounces back to confirmed bot-tip-2.
      setSelectedStoredSessionId('bot-tip-1')
      setSelectedStoredSessionId('bot-tip-2')

      profilesGate5.resolve({
        profiles: [
          {
            name: 'neo',
            canonical_session: {
              id: 'bot-root-1',
              last_active: 400,
              message_count: 9,
              resolved_id: 'bot-tip-2',
              title: 'Bot Chat'
            }
          }
        ]
      })

      await flushAsync()
      expect(rosterWatermarks.get('vps::neo')?.canonical?.tip).toBe('bot-tip-1')
      expect(rosterWatermarks.get('vps::neo')?.canonical?.count).toBe(4)

      // Negative control 4b: target focus cleared to null (e.g. tab close / new draft without hash change)
      // before late readThrough settles must monotonically invalidate the guard.
      setSelectedStoredSessionId(null)
      const profilesGate5b = deferred<Record<string, unknown>>()
      host.requestProfile = vi.fn(async (_route: unknown, method: string) => {
        if (method === 'profiles.list') {
          return profilesGate5b.promise
        }

        if (method === 'session.list') {
          return {
            sessions: [{ id: 'bot-root-1', message_count: 4, resolved_id: 'bot-tip-1', title: 'Bot Chat' }]
          }
        }

        return {}
      }) as never

      await expect(openRosterBot(remoteBot, { intent: 'in-place', label: 'Neo' })).resolves.toBe(true)
      setSelectedStoredSessionId(null)

      profilesGate5b.resolve({
        profiles: [
          {
            name: 'neo',
            canonical_session: {
              id: 'bot-root-1',
              last_active: 420,
              message_count: 9,
              resolved_id: 'bot-tip-1',
              title: 'Bot Chat'
            }
          }
        ]
      })

      await flushAsync()
      expect(rosterWatermarks.get('vps::neo')?.canonical?.count).toBe(4)

      // Negative control 4c: deferred observation with no focused session (openSession never moved focus from null,
      // OR initial side-chat focus cleared to null) must fail closed.
      for (const startFocus of [null, 'side-chat-cleared']) {
        setSelectedStoredSessionId(startFocus)
        const profilesGate5c = deferred<Record<string, unknown>>()
        host.openSession = vi.fn(async () => undefined) as never
        host.requestProfile = vi.fn(async (_route: unknown, method: string) => {
          if (method === 'profiles.list') {
            return profilesGate5c.promise
          }

          if (method === 'session.list') {
            return {
              sessions: [{ id: 'bot-root-1', message_count: 4, resolved_id: 'bot-tip-1', title: 'Bot Chat' }]
            }
          }

          return {}
        }) as never

        await expect(openRosterBot(remoteBot, { intent: 'in-place', label: 'Neo' })).resolves.toBe(true)
        if (startFocus) {
          setSelectedStoredSessionId(null)
        }

        profilesGate5c.resolve({
          profiles: [
            {
              name: 'neo',
              canonical_session: {
                id: 'bot-root-1',
                last_active: 430,
                message_count: 10,
                resolved_id: 'bot-tip-1',
                title: 'Bot Chat'
              }
            }
          ]
        })

        await flushAsync()
        expect(rosterWatermarks.get('vps::neo')?.canonical?.count).toBe(4)
      }
      _resetSessionOwnerHintsForTests()
      setSessionOwnerHint('bot-tip-1', {
        connectionId: 'vps',
        mode: 'remote',
        profile: 'neo',
        targetProfile: 'neo'
      })
      const profilesGate6 = deferred<Record<string, unknown>>()
      host.openSession = vi.fn(async (id: string) => {
        setSelectedStoredSessionId(id)
      }) as never
      host.requestProfile = vi.fn(async (_route: unknown, method: string) => {
        if (method === 'profiles.list') {
          return profilesGate6.promise
        }

        if (method === 'session.list') {
          return {
            sessions: [{ id: 'bot-root-1', message_count: 4, resolved_id: 'bot-tip-1', title: 'Bot Chat' }]
          }
        }

        return {}
      }) as never

      await expect(openRosterBot(remoteBot, { intent: 'in-place', label: 'Neo' })).resolves.toBe(true)
      // Ambiguous owner (two competing owner hints for the same stored session id -> focusedSessionOwner becomes null),
      // then restored back to neo: monotonic ownerLost must remain latched.
      setSessionOwnerHint('bot-tip-1', {
        connectionId: 'vps',
        mode: 'remote',
        profile: 'atlas',
        targetProfile: 'atlas'
      })
      _resetSessionOwnerHintsForTests()
      setSessionOwnerHint('bot-tip-1', {
        connectionId: 'vps',
        mode: 'remote',
        profile: 'neo',
        targetProfile: 'neo'
      })

      profilesGate6.resolve({
        profiles: [
          {
            name: 'neo',
            canonical_session: {
              id: 'bot-root-1',
              last_active: 450,
              message_count: 10,
              resolved_id: 'bot-tip-1',
              title: 'Bot Chat'
            }
          }
        ]
      })

      await flushAsync()
      expect(rosterWatermarks.get('vps::neo')?.canonical?.count).toBe(4)

      // Negative control 6: unresolved owner (no hint -> focusedSessionOwner === null while session id is focused) fails closed.
      _resetSessionOwnerHintsForTests()
      const profilesGate7 = deferred<Record<string, unknown>>()
      host.requestProfile = vi.fn(async (_route: unknown, method: string) => {
        if (method === 'profiles.list') {
          return profilesGate7.promise
        }

        if (method === 'session.list') {
          return {
            sessions: [{ id: 'bot-root-1', message_count: 4, resolved_id: 'bot-tip-1', title: 'Bot Chat' }]
          }
        }

        return {}
      }) as never

      await expect(openRosterBot(remoteBot, { intent: 'in-place', label: 'Neo' })).resolves.toBe(true)
      profilesGate7.resolve({
        profiles: [
          {
            name: 'neo',
            canonical_session: {
              id: 'bot-root-1',
              last_active: 460,
              message_count: 11,
              resolved_id: 'bot-tip-1',
              title: 'Bot Chat'
            }
          }
        ]
      })

      await flushAsync()
      expect(rosterWatermarks.get('vps::neo')?.canonical?.count).toBe(4)

      // Positive control 2 (blank draft hash-before-selection race): target hash commits while
      // `focusedStoredSessionId` is still null during confirmation; open must NOT falsely supersede,
      // and once React selects the target before late readThrough settles, watermark advances cleanly.
      window.location.hash = origHash
      setSelectedStoredSessionId(null)
      setSessionOwnerHint('bot-tip-1', {
        connectionId: 'vps',
        mode: 'remote',
        profile: 'neo',
        targetProfile: 'neo'
      })
      const profilesGateHashRace = deferred<Record<string, unknown>>()
      host.openSession = vi.fn(async (id: string) => {
        window.location.hash = `#/${id}`
        window.dispatchEvent(new HashChangeEvent('hashchange'))
        // Intentionally leave focusedStoredSessionId === null until after confirmation returns.
      }) as never
      host.requestProfile = vi.fn(async (_route: unknown, method: string) => {
        if (method === 'profiles.list') {
          return profilesGateHashRace.promise
        }

        if (method === 'session.list') {
          return {
            sessions: [{ id: 'bot-root-1', message_count: 4, resolved_id: 'bot-tip-1', title: 'Bot Chat' }]
          }
        }

        return {}
      }) as never

      await expect(openRosterBot(remoteBot, { intent: 'in-place', label: 'Neo' })).resolves.toBe(true)
      // React now commits stored-session selection before late readThrough settles.
      setSelectedStoredSessionId('bot-tip-1')
      profilesGateHashRace.resolve({
        profiles: [
          {
            name: 'neo',
            canonical_session: {
              id: 'bot-root-1',
              last_active: 500,
              message_count: 12,
              resolved_id: 'bot-tip-1',
              title: 'Bot Chat'
            }
          }
        ]
      })

      await flushAsync()
      expect(rosterWatermarks.get('vps::neo')?.canonical?.count).toBe(12)
    } finally {
      window.location.hash = origHash
      stop()
    }
  })

  it('fronted tile clears a latched failed hold immediately on session.list confirmation even while profiles.list readThrough is still pending', async () => {
    const failedGate = deferred<SessionOpenConfirmationVerdict>()
    holdSubmitsUntilConfirmed('bot-tip-1', failedGate.promise, BOT_HOLD_SCOPE)
    failedGate.resolve({ reason: 'prior confirmation failed', status: 'failed' })
    await failedGate.promise
    expect(hasSessionOpenConfirmationHold('bot-tip-1', BOT_HOLD_SCOPE)).toBe(true)

    setSelectedStoredSessionId('bot-tip-1')
    host.openSession = vi.fn(async () => undefined) as never
    host.focusOpenWorkspaceSession = vi.fn(() => 'bot-tip-1') as never

    const profilesGate = deferred<Record<string, unknown>>()
    const listGate = deferred<{ sessions: Array<Record<string, unknown>> }>()
    const callOrder: string[] = []
    host.requestProfile = vi.fn(async (_route: unknown, method: string) => {
      callOrder.push(method)

      if (method === 'profiles.list') {
        return profilesGate.promise
      }

      if (method === 'session.list') {
        return listGate.promise
      }

      return {}
    }) as never

    await expect(openRosterBot(BOT, { intent: 'in-place', label: 'Neo' })).resolves.toBe(true)
    expect(callOrder).toEqual(['profiles.list', 'session.list'])
    expect(hasSessionOpenConfirmationHold('bot-tip-1', BOT_HOLD_SCOPE)).toBe(true)

    // session.list confirms while profiles.list is STILL pending -> hold MUST clear right away!
    listGate.resolve({
      sessions: [{ id: 'bot-root-1', message_count: 10, resolved_id: 'bot-tip-1', title: 'Bot Chat' }]
    })
    for (let i = 0; i < 8; i += 1) {
      await Promise.resolve()
    }
    expect(hasSessionOpenConfirmationHold('bot-tip-1', BOT_HOLD_SCOPE)).toBe(false)

    // Settle pending profiles.list cleanly so no timer/promise leaks
    profilesGate.resolve({ profiles: [] })
  })
})

describe('5s roster poll deduplication', () => {
  it('passes activeConnectionId to profileRoutes and fires host.agents in parallel on the same tick', async () => {
    const routesGate = deferred<Array<{ connectionId: string; mode: 'remote'; profile: string; targetProfile: string }>>()
    const agentsGate = deferred<{ agents: []; primaryConnectionId: string; sources: [] }>()
    const callOrder: string[] = []

    const profileRoutesMock = vi.fn(async (_connectionId?: string) => {
      callOrder.push('profileRoutes:start')

      return routesGate.promise
    })

    const agentsMock = vi.fn(async () => {
      callOrder.push('agents:start')

      return agentsGate.promise
    })

    host.profileRoutes = profileRoutesMock as never
    host.agents = agentsMock as never
    host.request = vi.fn(async () => ({ profiles: [{ name: 'default' }] })) as never
    host.requestProfile = vi.fn(async () => ({ profiles: [{ name: 'default' }] })) as never

    const activeConnectionId = host.state.connectionId.get()
    const options = rosterQueryOptions(activeConnectionId)
    const run = options.queryFn()

    // Both profileRoutes and agents are kicked off before either resolves so
    // Electron main's single-flight enumeration cache serves both with 1 GET /api/profiles.
    expect(callOrder).toEqual(['agents:start', 'profileRoutes:start'])
    expect(profileRoutesMock).toHaveBeenCalledWith(activeConnectionId || undefined)

    const connId = host.state.connectionId.get() || 'local'
    routesGate.resolve([{ connectionId: connId, mode: 'remote', profile: 'default', targetProfile: 'default' }])
    agentsGate.resolve({ agents: [], primaryConnectionId: connId, sources: [] })

    const snapshot = await run
    expect(Array.isArray(snapshot.profiles)).toBe(true)
  })

  it.each([
    ['sources: [null]', { agents: [], primaryConnectionId: 'local', sources: [null] }],
    ['sources: {}', { agents: [], primaryConnectionId: 'local', sources: {} }],
    ['sources: [{}]', { agents: [], primaryConnectionId: 'local', sources: [{}] }],
    ['sources: [{ reachable: true }]', { agents: [], primaryConnectionId: 'local', sources: [{ reachable: true }] }],
    ['array union', []],
    ['primitive union', 'bad']
  ])(
    'settles cleanly without hanging unionRead or poisoning inflightRosterSnapshots when host.agents returns malformed %s',
    async (_label, malformed) => {
      host.profileRoutes = undefined as never
      host.agents = vi.fn(async () => malformed) as never
      host.request = vi.fn(async () => ({ profiles: [{ name: 'default' }] })) as never
      host.requestProfile = vi.fn(async () => ({ profiles: [{ name: 'default' }] })) as never

      const activeConnectionId = host.state.connectionId.get()
      const options = rosterQueryOptions(activeConnectionId)

      let timer: ReturnType<typeof setTimeout> | undefined
      const outcome = await Promise.race([
        options.queryFn().then(snapshot => ({ snapshot, status: 'settled' as const })),
        new Promise<{ status: 'pending' }>(resolve => {
          timer = setTimeout(() => resolve({ status: 'pending' }), 500)
        })
      ]).finally(() => {
        clearTimeout(timer)
      })

      expect(outcome.status).toBe('settled')
      if (outcome.status === 'settled') {
        expect(outcome.snapshot.profiles?.map(row => row.name)).toEqual(['default'])
        expect(outcome.snapshot.sources).toBeUndefined()
      }

      // A follow-up valid poll on the same key must succeed cleanly (no poisoned in-flight cache).
      host.agents = vi.fn(async () => ({
        agents: [{ connectionId: activeConnectionId || 'local', connectionKind: 'local', handle: 'default', profile: 'default' }],
        primaryConnectionId: activeConnectionId || 'local',
        sources: [{ connectionId: activeConnectionId || 'local', kind: 'local', reachable: true }]
      })) as never

      const recovered = await options.queryFn()
      expect(recovered.profiles?.map(row => row.name)).toEqual(['default'])
      expect(recovered.sources?.map(source => source.connectionId)).toEqual([activeConnectionId || 'local'])
    }
  )
})
