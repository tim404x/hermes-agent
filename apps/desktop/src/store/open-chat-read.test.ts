// @vitest-environment jsdom
import { renderHook } from '@testing-library/react'
import { beforeEach, describe, expect, it, vi } from 'vitest'

import { $routeOverlayOpen, $workspaceIsPage, sessionRoute } from '@/app/routes'
import { useRouteResume } from '@/app/session/hooks/use-route-resume'
import { group } from '@/components/pane-shell/tree/model'
import { $layoutTree, noteActiveTreeGroup } from '@/components/pane-shell/tree/store'
import { createClientSessionState } from '@/lib/chat-runtime'
import type { SessionInfo } from '@/types/hermes'

import { deferred } from '../test/deferred'
import { makeSessionInfo } from '../test/session-info'

type UnreadOwner = null | string | { connectionId?: null | string; profile?: null | string }

const patch = vi.fn((_id: string, _unread: boolean, _owner?: UnreadOwner) => Promise.resolve({ ok: true }))

vi.mock('@/hermes', async importOriginal => ({
  ...(await importOriginal<Record<string, unknown>>()),
  setSessionUnreadRemote: (id: string, unread: boolean, owner?: UnreadOwner) => patch(id, unread, owner)
}))

import { setPrimaryGatewayConnection } from './gateway'
import { watchOpenChatRead } from './open-chat-read'
import { $activeGatewayProfile } from './profile'
import {
  $connection,
  $cronSessions,
  $messagingSessions,
  $selectedStoredSessionId,
  $sessionResumeRequest,
  requestSessionResume,
  $sessions,
  $unlistedSessionOwnerRows,
  _resetSessionOwnerHintsForTests,
  forgetSessionOwnerHintsForSession,
  setSelectedStoredSessionId,
  setSessionOwnerHint,
  setSessions,
  setUnlistedSessionOwnerRows
} from './session'
import {
  clearSessionOpenConfirmation,
  holdSubmitsUntilConfirmed,
  type SessionOpenConfirmationVerdict
} from './session-open-confirmation'
import { $sessionTiles, clearAllSessionStates, publishSessionState } from './session-states'
import { $listedRows, $unreadWriteGuard, type HiddenChatRead, markSessionUnread, readOpenedChat, setHiddenChatReadRows } from './session-unread-remote'

// The gateway's `last_read_at` is what the other devices see. Opening a chat stamps it once, so a reply
// that lands in the chat on screen would show there as unread (#171466).

watchOpenChatRead()

let chat = 0
let id = ''
const row = (over: Partial<SessionInfo> = {}) => makeSessionInfo({ id, last_read_at: 10, message_count: 2, unread: false, ...over })
const settle = () => new Promise(resolve => setTimeout(resolve))
const PREVIEW = 'preview-tile:file:test'

const front = (active: string, ...panes: string[]) =>
  $layoutTree.set(group(['workspace', PREVIEW, ...panes], { active, id: 'main' }))

const writes = () => patch.mock.calls.map(([, unread]) => unread)
const owners = () => patch.mock.calls.map(([, , owner]) => owner)

const alpha = { connectionId: 'local', profile: 'alpha' }
const work = { connectionId: 'local', profile: 'work' }

/** The same id on both agents, alpha's listed first, both unread again. */
const listTwins = () => {
  $unreadWriteGuard.set(new Map())
  setSessions(
    [alpha, work].map(({ connectionId, profile }) =>
      row({ connection_id: connectionId, last_read_at: 0, profile, unread: true })
    )
  )
}

/** Main driven by the real route resume: `click` queues a request for that owner, `back` only changes the address. */
function mainChat() {
  const selected = { current: null as null | string }
  const none = { current: null }

  const resumeSession = async (sessionId: string) => {
    selected.current = sessionId
    setSelectedStoredSessionId(sessionId)
  }

  const go = (sessionId: string, owner?: typeof alpha) => {
    window.location.hash = sessionRoute(sessionId, owner)
    const [locationPathname, search = ''] = sessionRoute(sessionId, owner).split('?')

    return { locationPathname, locationSearch: search && `?${search}`, routedSessionId: sessionId }
  }

  const fixed = {
    activeSessionId: null,
    activeSessionIdRef: none,
    creatingSessionRef: { current: false },
    currentView: 'chat',
    freshDraftReady: false,
    gatewayState: 'open',
    resumeExhaustedSessionId: null,
    resumeFailedSessionId: null,
    resumeSession,
    runtimeIdByStoredSessionIdRef: { current: new Map<string, string>() },
    selectedStoredSessionIdRef: selected,
    startFreshSessionDraft: () => undefined
  }

  const { rerender } = renderHook(
    (at: ReturnType<typeof go>) =>
      useRouteResume({
        ...fixed,
        ...at,
        selectedStoredSessionId: selected.current,
        sessionResumeRequest: $sessionResumeRequest.get()
      }),
    { initialProps: go('first-chat') }
  )

  return {
    back: (sessionId: string, owner?: typeof alpha) => rerender(go(sessionId, owner)),
    click: (sessionId: string, owner?: typeof alpha) => {
      requestSessionResume(sessionId, owner)
      rerender(go(sessionId, owner))
    }
  }
}

describe('the chat on screen stays read for the other devices', () => {
  beforeEach(() => {
    clearAllSessionStates()
    clearSessionOpenConfirmation()
    _resetSessionOwnerHintsForTests({ storage: true })
    setPrimaryGatewayConnection(null)
    $connection.set(null)
    $activeGatewayProfile.set('default')
    $layoutTree.set(null)
    $sessionTiles.set([])
    $routeOverlayOpen.set(false)
    $workspaceIsPage.set(false)
    window.location.hash = ''
    $sessions.set([])
    $cronSessions.set([])
    $messagingSessions.set([])
    $unlistedSessionOwnerRows.set([])
    $listedRows.set({})
    $selectedStoredSessionId.set(null)
    $sessionResumeRequest.set(null)
    _resetSessionOwnerHintsForTests({ storage: true })
    $unreadWriteGuard.set(new Map())
    setHiddenChatReadRows('bots', [])
    setUnlistedSessionOwnerRows([])
    patch.mockReset()
    patch.mockResolvedValue({ ok: true })
    vi.spyOn(document, 'hasFocus').mockReturnValue(true)
    vi.spyOn(document, 'visibilityState', 'get').mockReturnValue('visible')
    id = `chat-${++chat}`
  })

  it('moves the watermark once per reply, and not for a page older than the write', async () => {
    setSessions([row()])
    $selectedStoredSessionId.set(id)
    setSessions([row({ message_count: 4, unread: true })])
    await settle()
    setSessions([row({ message_count: 4, unread: true, title: 'older page' })])
    await settle()
    expect(writes()).toEqual([false])

    setSessions([row({ last_read_at: 20, message_count: 6, unread: true })])
    expect(writes()).toEqual([false, false])
  })

  it('leaves the reply unread while the window is in the background, until it is focused', () => {
    vi.mocked(document.hasFocus).mockReturnValue(false)
    setSessions([row()])
    $selectedStoredSessionId.set(id)
    setSessions([row({ message_count: 4, unread: true })])
    expect(writes()).toEqual([])

    vi.mocked(document.hasFocus).mockReturnValue(true)
    window.dispatchEvent(new Event('focus'))
    expect(writes()).toEqual([false])
  })

  it('leaves a reply unread while a file preview or a page covers the chat, until it shows again', () => {
    setSessions([row()])
    $selectedStoredSessionId.set(id)
    front('workspace')
    noteActiveTreeGroup('main')
    front(PREVIEW)
    setSessions([row({ message_count: 4, unread: true })])
    expect(writes()).toEqual([])

    $routeOverlayOpen.set(true)
    front('workspace')
    expect(writes()).toEqual([])

    $routeOverlayOpen.set(false)
    expect(writes()).toEqual([false])
  })

  it('reads a chat opened behind a page only once it shows', () => {
    $routeOverlayOpen.set(true)
    setSessions([row({ last_read_at: 0, unread: true })])
    setSelectedStoredSessionId(id)
    expect(writes()).toEqual([])

    $routeOverlayOpen.set(false)
    expect(writes()).toEqual([false])
  })

  it("does not read another agent's chat that shares the fronted tab's id", () => {
    const tile = `session-tile:${id}`
    $sessionTiles.set([{ id: 't', ownerProfile: 'beta', storedSessionId: id } as never])
    setSessions([row({ last_read_at: 0, profile: 'alpha', unread: true })])
    front('workspace', tile)
    noteActiveTreeGroup('main')
    front(tile, tile)
    expect(writes()).toEqual([])

    setSessions([row({ last_read_at: 0, profile: 'beta', unread: true })])
    front('workspace', tile)
    front(tile, tile)
    expect(writes()).toEqual([false])
  })

  it("reads only the opened agent's chat in main when another agent's shares its id", () => {
    // Main has no tab to name the owner, and alpha is listed first.
    listTwins()
    requestSessionResume(id, work)
    setSelectedStoredSessionId(id)
    expect(owners()).toEqual([work])

    // Back to it with no request of its own: the recorded route still names work.
    setSelectedStoredSessionId(null)
    requestSessionResume('another-chat')
    listTwins()
    setSelectedStoredSessionId(id)
    expect(owners()).toEqual([work, work])

    // Both routes are recorded now: the click decides.
    setSelectedStoredSessionId(null)
    listTwins()
    requestSessionResume(id, alpha)
    setSelectedStoredSessionId(id)
    expect(owners()).toEqual([work, work, alpha])
  })

  it("Back reads the agent its address names, not the same-id chat of another agent opened since", () => {
    const main = mainChat()

    for (const covered of [false, true]) {
      patch.mockClear()
      listTwins()
      main.click(id, alpha)
      main.click('another-chat')
      listTwins()
      main.click(id, work)
      main.back('another-chat')
      listTwins()
      expect(owners()).toEqual([alpha, work])

      // The last request for this id is still work's, and both routes are recorded.
      $workspaceIsPage.set(covered)
      main.back(id, alpha)
      $workspaceIsPage.set(false)
      expect(owners()).toEqual([alpha, work, alpha])
      main.back('another-chat')
    }
  })

  it('Back to an address that names no agent reads neither same-id chat when both were opened', () => {
    const main = mainChat()
    listTwins()
    main.click(id, alpha)
    main.click('another-chat')
    main.click(id, work)
    main.back('another-chat')
    listTwins()
    patch.mockClear()

    main.back(id)
    expect($selectedStoredSessionId.get()).toBe(id)
    expect(owners()).toEqual([])
  })

  it('still reads a chat of another agent that names no owner, before its gateway is in front', () => {
    setSessions([row({ last_read_at: 0, profile: 'work', unread: true })])
    requestSessionResume(id)
    setSelectedStoredSessionId(id)
    expect(patch.mock.calls).toEqual([[id, false, 'work']])
  })

  it('keeps a chat marked unread by hand unread until it is opened again', async () => {
    setSessions([row()])
    $selectedStoredSessionId.set(id)
    await markSessionUnread(id, true)
    $unreadWriteGuard.set(new Map())
    setSessions([row({ last_read_at: 0, unread: true, title: 'next page' })])
    expect(writes()).toEqual([true])

    setSelectedStoredSessionId(null)
    setSelectedStoredSessionId(id)
    expect(writes()).toEqual([true, false])
  })

  it('does not repeat a write the gateway refuses', async () => {
    patch.mockRejectedValue(new Error('403'))
    setSessions([row({ last_read_at: null })])
    $selectedStoredSessionId.set(id)
    setSessions([row({ last_read_at: null, title: 'next page' })])
    await settle()
    setSessions([row({ last_read_at: null, title: 'and the next' })])
    await settle()
    expect(writes()).toEqual([false])
  })

  // A bot's own chat is in no list: its plugin publishes the gateway's read state for it.
  const ops = { connectionId: 'remote-a', profile: 'ops' }
  const botChat = (over: Partial<HiddenChatRead> = {}): HiddenChatRead => ({
    connectionId: ops.connectionId,
    id,
    lastReadAt: 10,
    messageCount: 2,
    otherIds: ['bot-root'],
    profile: ops.profile,
    unread: false,
    ...over
  })

  it("reads a bot's own chat marked unread elsewhere once its transcript shows, on the bot's gateway", () => {
    $routeOverlayOpen.set(true)
    setHiddenChatReadRows('bots', [botChat({ lastReadAt: 0, unread: true })])
    requestSessionResume(id, ops)
    setSelectedStoredSessionId(id)
    expect(writes()).toEqual([])

    $routeOverlayOpen.set(false)
    expect(patch.mock.calls).toEqual([[id, false, ops]])
  })

  it("moves a bot chat's watermark once per reply while it is on screen", () => {
    setHiddenChatReadRows('bots', [botChat()])
    requestSessionResume(id, ops)
    setSelectedStoredSessionId(id)
    expect(writes()).toEqual([])

    setHiddenChatReadRows('bots', [botChat({ messageCount: 4, unread: true })])
    setHiddenChatReadRows('bots', [botChat({ messageCount: 4, unread: true })])
    expect(writes()).toEqual([false])
  })

  it('reads a reply to an open bot chat although its open left an older stub in the loaded rows', () => {
    setUnlistedSessionOwnerRows([row({ connection_id: ops.connectionId, profile: ops.profile })])
    setHiddenChatReadRows('bots', [botChat()])
    requestSessionResume(id, ops)
    setSelectedStoredSessionId(id)
    expect(patch).not.toHaveBeenCalled()

    setHiddenChatReadRows('bots', [botChat({ lastReadAt: 10, messageCount: 4, unread: true })])
    expect(patch.mock.calls).toEqual([[id, false, ops]])
  })

  it('reads a bot chat marked unread elsewhere that a tab opened under its registry id', () => {
    setHiddenChatReadRows('bots', [botChat({ id: 'bot-tip', lastReadAt: 0, otherIds: [id], unread: true })])
    requestSessionResume(id, ops)
    setSelectedStoredSessionId(id)
    expect(patch.mock.calls).toEqual([['bot-tip', false, ops]])
  })

  it("leaves a bot chat's reply unread while the window is in the background", () => {
    vi.mocked(document.hasFocus).mockReturnValue(false)
    requestSessionResume(id, ops)
    setSelectedStoredSessionId(id)
    setHiddenChatReadRows('bots', [botChat({ messageCount: 4, unread: true })])
    expect(writes()).toEqual([])
  })

  it('starts no read tracking on a messaging chat', () => {
    $messagingSessions.set([row({ last_read_at: null, source: 'telegram' })])
    setSelectedStoredSessionId(id)
    expect(writes()).toEqual([])
  })

  it('never PATCHes gw-A/neo/X when gw-B/neo/X is opened on primary selection, across initial, delayed visibility, reply, and working transitions', async () => {
    const rowA = row({ connection_id: 'gw-A', last_read_at: 10, message_count: 4, profile: 'neo', unread: true })
    setSessions([rowA])
    setSessionOwnerHint(id, { connectionId: 'gw-B', mode: 'remote', profile: 'neo', targetProfile: 'neo' })

    $routeOverlayOpen.set(true)
    setSelectedStoredSessionId(id)
    expect(patch).not.toHaveBeenCalled()

    // Delayed visibility & focus changes must keep gw-A untouched.
    $routeOverlayOpen.set(false)
    vi.mocked(document.hasFocus).mockReturnValue(false)
    vi.mocked(document.hasFocus).mockReturnValue(true)
    window.dispatchEvent(new Event('focus'))
    document.dispatchEvent(new Event('visibilitychange'))
    expect(patch).not.toHaveBeenCalled()

    // Continuing reply on gw-A + working transition on X must still never PATCH gw-A.
    setSessions([row({ connection_id: 'gw-A', last_read_at: 10, message_count: 6, profile: 'neo', unread: true })])
    const working = { ...createClientSessionState(null), busy: true, storedSessionId: id }
    publishSessionState('rt-gw-b', working)
    publishSessionState('rt-gw-b', { ...working, busy: false })
    await settle()

    expect(patch).not.toHaveBeenCalled()
    expect($sessions.get().find(s => s.connection_id === 'gw-A')?.unread).toBe(true)

    // When gw-B/neo/X itself has an unread row, ONLY gw-B is PATCHed; gw-A stays unread.
    const rowB = row({ connection_id: 'gw-B', last_read_at: 10, message_count: 4, profile: 'neo', unread: true })
    setSessions([row({ connection_id: 'gw-A', last_read_at: 10, message_count: 6, profile: 'neo', unread: true }), rowB])
    await settle()

    expect(patch).toHaveBeenCalledTimes(1)
    expect(patch).toHaveBeenCalledWith(id, false, { connectionId: 'gw-B', profile: 'neo' })
    expect($sessions.get().find(s => s.connection_id === 'gw-A')?.unread).toBe(true)
    expect($sessions.get().find(s => s.connection_id === 'gw-B')?.unread).toBe(false)
  })

  it('preserves tile ownerRoute connectionId so fronting gw-B/neo/X tile never PATCHes gw-A/neo/X', async () => {
    const tile = `session-tile:${id}`
    $sessionTiles.set([
      {
        id: 't-b',
        ownerProfile: 'neo',
        ownerRoute: { connectionId: 'gw-B', mode: 'remote', profile: 'neo', targetProfile: 'neo' },
        storedSessionId: id
      } as never
    ])
    setSessions([row({ connection_id: 'gw-A', last_read_at: 0, message_count: 4, profile: 'neo', unread: true })])
    front('workspace', tile)
    noteActiveTreeGroup('main')
    front(tile, tile)
    await settle()
    expect(patch).not.toHaveBeenCalled()

    // Continuing reply on gw-A while gw-B tile stays in front must still not PATCH gw-A.
    setSessions([row({ connection_id: 'gw-A', last_read_at: 10, message_count: 6, profile: 'neo', unread: true })])
    await settle()
    expect(patch).not.toHaveBeenCalled()

    // Listing gw-B/neo/X reads ONLY gw-B.
    setSessions([
      row({ connection_id: 'gw-A', last_read_at: 10, message_count: 6, profile: 'neo', unread: true }),
      row({ connection_id: 'gw-B', last_read_at: 10, message_count: 6, profile: 'neo', unread: true })
    ])
    await settle()
    expect(patch).toHaveBeenCalledTimes(1)
    expect(patch).toHaveBeenCalledWith(id, false, { connectionId: 'gw-B', profile: 'neo' })
    expect($sessions.get().find(s => s.connection_id === 'gw-A')?.unread).toBe(true)
  })

  it('blocks initial and continuing watcher reads while preview confirmation is pending or failed, preserving targetProfile', async () => {
    const holdScope = { connectionId: 'gw-B', profile: 'neo-alias', targetProfile: 'neo' }
    const gate = deferred<SessionOpenConfirmationVerdict>()
    holdSubmitsUntilConfirmed(id, gate.promise, holdScope)
    setSessionOwnerHint(id, { connectionId: 'gw-B', mode: 'remote', profile: 'neo-alias', targetProfile: 'neo' })

    setSessions([
      row({ connection_id: 'gw-A', last_read_at: 10, message_count: 4, profile: 'neo', unread: true }),
      row({ connection_id: 'gw-B', last_read_at: 10, message_count: 4, profile: 'neo-alias', unread: true }),
      row({ connection_id: 'gw-B', last_read_at: 10, message_count: 4, profile: 'neo', unread: true })
    ])

    // Provisional preview selection must trigger ZERO PATCHes while hold is pending.
    setSelectedStoredSessionId(id)
    expect(patch).not.toHaveBeenCalled()

    // Delayed visibility, focus, list refresh, and working completion while still held: ZERO PATCHes.
    $routeOverlayOpen.set(true)
    $routeOverlayOpen.set(false)
    window.dispatchEvent(new Event('focus'))
    document.dispatchEvent(new Event('visibilitychange'))
    setSessions([
      row({ connection_id: 'gw-A', last_read_at: 10, message_count: 6, profile: 'neo', unread: true }),
      row({ connection_id: 'gw-B', last_read_at: 10, message_count: 6, profile: 'neo-alias', unread: true }),
      row({ connection_id: 'gw-B', last_read_at: 10, message_count: 6, profile: 'neo', unread: true })
    ])
    const working = { ...createClientSessionState(null), busy: true, storedSessionId: id }
    publishSessionState('rt-preview', working)
    publishSessionState('rt-preview', { ...working, busy: false })
    await settle()
    expect(patch).not.toHaveBeenCalled()

    // Failed/superseded hold stays latched and keeps blocking reads.
    gate.resolve({ reason: 'registry failed', status: 'failed' })
    await settle()
    window.dispatchEvent(new Event('focus'))
    setSessions([
      row({ connection_id: 'gw-A', last_read_at: 10, message_count: 8, profile: 'neo', unread: true }),
      row({ connection_id: 'gw-B', last_read_at: 10, message_count: 8, profile: 'neo-alias', unread: true }),
      row({ connection_id: 'gw-B', last_read_at: 10, message_count: 8, profile: 'neo', unread: true })
    ])
    await settle()
    expect(patch).not.toHaveBeenCalled()

    // Once confirmed, continuing read PATCHes ONLY gw-B targetProfile neo, never gw-A or alias.
    clearSessionOpenConfirmation(id, { connectionId: 'gw-B', targetProfile: 'neo' })
    await settle()

    expect(patch).toHaveBeenCalledTimes(1)
    expect(patch).toHaveBeenCalledWith(id, false, { connectionId: 'gw-B', profile: 'neo' })
    expect($sessions.get().find(s => s.connection_id === 'gw-A')?.unread).toBe(true)
    expect($sessions.get().find(s => s.connection_id === 'gw-B' && s.profile === 'neo-alias')?.unread).toBe(true)
    expect($sessions.get().find(s => s.connection_id === 'gw-B' && s.profile === 'neo')?.unread).toBe(false)
  })

  it('catches up automatically when a preview hold resolves confirmed, while redirected stays latched', async () => {
    const redirectedId = `chat-${++chat}`
    const redirectGate = deferred<SessionOpenConfirmationVerdict>()
    holdSubmitsUntilConfirmed(redirectedId, redirectGate.promise, {
      connectionId: 'gw-B',
      profile: 'neo-alias',
      targetProfile: 'neo'
    })
    setSessionOwnerHint(redirectedId, {
      connectionId: 'gw-B',
      mode: 'remote',
      profile: 'neo-alias',
      targetProfile: 'neo'
    })
    setSessions([
      row({ connection_id: 'gw-A', id: redirectedId, last_read_at: 10, message_count: 4, profile: 'neo', unread: true }),
      row({ connection_id: 'gw-B', id: redirectedId, last_read_at: 10, message_count: 4, profile: 'neo', unread: true })
    ])
    setSelectedStoredSessionId(redirectedId)
    redirectGate.resolve({ sessionId: 'rotated-tip', status: 'redirected' })
    await settle()
    window.dispatchEvent(new Event('focus'))
    await settle()
    expect(patch).not.toHaveBeenCalled()

    const confirmedGate = deferred<SessionOpenConfirmationVerdict>()
    holdSubmitsUntilConfirmed(id, confirmedGate.promise, {
      connectionId: 'gw-B',
      profile: 'neo-alias',
      targetProfile: 'neo'
    })
    setSessionOwnerHint(id, { connectionId: 'gw-B', mode: 'remote', profile: 'neo-alias', targetProfile: 'neo' })
    setSessions([
      row({ connection_id: 'gw-A', last_read_at: 10, message_count: 4, profile: 'neo', unread: true }),
      row({ connection_id: 'gw-B', last_read_at: 10, message_count: 4, profile: 'neo', unread: true })
    ])
    setSelectedStoredSessionId(id)
    await settle()
    expect(patch).not.toHaveBeenCalled()

    confirmedGate.resolve({ sessionId: id, status: 'confirmed' })
    await settle()
    expect(patch).toHaveBeenCalledTimes(1)
    expect(patch).toHaveBeenCalledWith(id, false, { connectionId: 'gw-B', profile: 'neo' })
    expect($sessions.get().find(s => s.connection_id === 'gw-A')?.unread).toBe(true)
    expect($sessions.get().find(s => s.connection_id === 'gw-B')?.unread).toBe(false)
  })

  it('preserves explicit readOpenedChat owner across continuing reads even without a session owner hint', async () => {
    setSessions([row({ connection_id: 'gw-A', last_read_at: 10, message_count: 4, profile: 'neo', unread: true })])
    $routeOverlayOpen.set(true)
    $selectedStoredSessionId.set(id)
    readOpenedChat(id, { connectionId: 'gw-B', profile: 'neo', targetProfile: 'neo' })
    $routeOverlayOpen.set(false)
    await settle()
    expect(patch).not.toHaveBeenCalled()

    setSessions([row({ connection_id: 'gw-A', last_read_at: 10, message_count: 6, profile: 'neo', unread: true })])
    window.dispatchEvent(new Event('focus'))
    await settle()
    expect(patch).not.toHaveBeenCalled()
    expect($sessions.get().find(s => s.connection_id === 'gw-A')?.unread).toBe(true)

    setSessions([
      row({ connection_id: 'gw-A', last_read_at: 10, message_count: 6, profile: 'neo', unread: true }),
      row({ connection_id: 'gw-B', last_read_at: 10, message_count: 6, profile: 'neo', unread: true })
    ])
    await settle()
    expect(patch).toHaveBeenCalledTimes(1)
    expect(patch).toHaveBeenCalledWith(id, false, { connectionId: 'gw-B', profile: 'neo' })
    expect($sessions.get().find(s => s.connection_id === 'gw-A')?.unread).toBe(true)
  })

  it('revalidates owner and confirmation hold when a chat opened behind an overlay becomes visible later', async () => {
    const rowA = row({ connection_id: 'gw-A', last_read_at: 0, message_count: 2, profile: 'neo', unread: true })
    const rowB = row({ connection_id: 'gw-B', last_read_at: 0, message_count: 2, profile: 'neo', unread: true })
    setSessions([rowA, rowB])

    // 1. Queued behind overlay for gw-A, then a confirmation hold is armed before overlay closes -> no PATCH.
    setSessionOwnerHint(id, { connectionId: 'gw-A', mode: 'remote', profile: 'neo', targetProfile: 'neo' })
    $routeOverlayOpen.set(true)
    setSelectedStoredSessionId(id)
    const gateA = deferred<SessionOpenConfirmationVerdict>()
    holdSubmitsUntilConfirmed(id, gateA.promise, { connectionId: 'gw-A', targetProfile: 'neo' })
    $routeOverlayOpen.set(false)
    await settle()
    expect(patch).not.toHaveBeenCalled()

    // 2. Pending open queued for gw-A while hidden, then live owner switches to gw-B before visibility returns -> gw-A must NOT be PATCHed and gw-B IS read.
    clearSessionOpenConfirmation()
    setSelectedStoredSessionId(null)
    $routeOverlayOpen.set(true)
    setSelectedStoredSessionId(id)
    forgetSessionOwnerHintsForSession(id)
    setSessionOwnerHint(id, { connectionId: 'gw-B', mode: 'remote', profile: 'neo', targetProfile: 'neo' })
    $routeOverlayOpen.set(false)
    await settle()
    expect(patch).toHaveBeenCalledTimes(1)
    expect(patch).toHaveBeenCalledWith(id, false, { connectionId: 'gw-B', profile: 'neo' })
    expect($sessions.get().find(s => s.connection_id === 'gw-A')?.unread).toBe(true)
    expect($sessions.get().find(s => s.connection_id === 'gw-B')?.unread).toBe(false)

    // 3. Explicit readOpenedChat with gw-B owner queued behind overlay -> preserves gw-B when overlay closes.
    patch.mockClear()
    $unreadWriteGuard.set(new Map())
    setSessions([
      row({ connection_id: 'gw-A', last_read_at: 0, message_count: 2, profile: 'neo', unread: true }),
      row({ connection_id: 'gw-B', last_read_at: 0, message_count: 2, profile: 'neo', unread: true })
    ])
    $routeOverlayOpen.set(true)
    readOpenedChat(id, { connectionId: 'gw-B', profile: 'neo', targetProfile: 'neo' })
    $routeOverlayOpen.set(false)
    await settle()
    expect(patch).toHaveBeenCalledTimes(1)
    expect(patch).toHaveBeenCalledWith(id, false, { connectionId: 'gw-B', profile: 'neo' })
    expect($sessions.get().find(s => s.connection_id === 'gw-A')?.unread).toBe(true)
  })

  it('isolates confirmation holds by gateway and fails closed when bare selection is ambiguous across gateways', async () => {
    // Hold on gw-A must NOT block legitimate unheld read on gw-B.
    const gateA = deferred<SessionOpenConfirmationVerdict>()
    holdSubmitsUntilConfirmed(id, gateA.promise, { connectionId: 'gw-A', targetProfile: 'neo' })
    setSessionOwnerHint(id, { connectionId: 'gw-B', mode: 'remote', profile: 'neo', targetProfile: 'neo' })
    setSessions([
      row({ connection_id: 'gw-A', last_read_at: 10, message_count: 4, profile: 'neo', unread: true }),
      row({ connection_id: 'gw-B', last_read_at: 10, message_count: 4, profile: 'neo', unread: true })
    ])
    setSelectedStoredSessionId(id)
    await settle()
    expect(patch).toHaveBeenCalledTimes(1)
    expect(patch).toHaveBeenCalledWith(id, false, { connectionId: 'gw-B', profile: 'neo' })
    expect($sessions.get().find(s => s.connection_id === 'gw-A')?.unread).toBe(true)

    // Ambiguous bare selection with rows on two gateways and no hint/tile route -> fail closed.
    const id2 = `chat-${++chat}`
    patch.mockClear()
    clearSessionOpenConfirmation()
    setSessions([
      row({ connection_id: 'gw-A', id: id2, last_read_at: 10, message_count: 4, profile: 'neo', unread: true }),
      row({ connection_id: 'gw-B', id: id2, last_read_at: 10, message_count: 4, profile: 'neo', unread: true })
    ])
    setSelectedStoredSessionId(id2)
    await settle()
    expect(patch).not.toHaveBeenCalled()
  })

  it('keeps legitimate single connection-tagged listed reads working on open and after working finishes', async () => {
    setSessions([row({ connection_id: 'machine-b', last_read_at: 10, message_count: 4, profile: 'agent-a', unread: true })])
    setSelectedStoredSessionId(id)
    await settle()
    expect(patch).toHaveBeenCalledTimes(1)
    expect(patch).toHaveBeenCalledWith(id, false, { connectionId: 'machine-b', profile: 'agent-a' })

    patch.mockClear()
    const working = { ...createClientSessionState(null), busy: true, storedSessionId: id }
    publishSessionState('rt-machine-b', working)
    setSessions([row({ connection_id: 'machine-b', last_read_at: 20, message_count: 6, profile: 'agent-a', unread: true })])
    await settle()
    expect(patch).not.toHaveBeenCalled()

    publishSessionState('rt-machine-b', { ...working, busy: false })
    await settle()
    expect(patch).toHaveBeenCalledTimes(1)
    expect(patch).toHaveBeenCalledWith(id, false, { connectionId: 'machine-b', profile: 'agent-a' })
  })

  it('fails closed when a focused tile, unlisted owner stub, or held preview hint disappears', async () => {
    // (a) Focused gw-B tile removed before its pane disappears -> never reinterpret as primary gw-A.
    const tileId = `chat-${++chat}`
    const tilePane = `session-tile:${tileId}`
    $sessionTiles.set([
      {
        id: 't-vanish',
        ownerProfile: 'neo',
        ownerRoute: { connectionId: 'gw-B', mode: 'remote', profile: 'neo', targetProfile: 'neo' },
        storedSessionId: tileId
      } as never
    ])
    setSessions([row({ connection_id: 'gw-A', id: tileId, last_read_at: 10, message_count: 4, profile: 'neo', unread: true })])
    front(tilePane, tilePane)
    noteActiveTreeGroup('main')
    $sessionTiles.set([])
    window.dispatchEvent(new Event('focus'))
    await settle()
    expect(patch).not.toHaveBeenCalled()

    // (b) Unlisted gw-B owner stub disappears while gw-A row is listed -> keeps bound gw-B, never PATCHes gw-A.
    const stubId = `chat-${++chat}`
    $layoutTree.set(null)
    $unlistedSessionOwnerRows.set([row({ connection_id: 'gw-B', id: stubId, profile: 'neo', unread: false })])
    setSessions([row({ connection_id: 'gw-A', id: stubId, last_read_at: 10, message_count: 4, profile: 'neo', unread: true })])
    setSelectedStoredSessionId(stubId)
    $unlistedSessionOwnerRows.set([])
    setSessions([row({ connection_id: 'gw-A', id: stubId, last_read_at: 10, message_count: 6, profile: 'neo', unread: true })])
    await settle()
    expect(patch).not.toHaveBeenCalled()

    // (c) Held gw-B preview hint evicted while gw-A row is listed -> keeps bound gw-B, never PATCHes gw-A.
    const heldId = `chat-${++chat}`
    const gate = deferred<SessionOpenConfirmationVerdict>()
    holdSubmitsUntilConfirmed(heldId, gate.promise, { connectionId: 'gw-B', targetProfile: 'neo' })
    setSessionOwnerHint(heldId, { connectionId: 'gw-B', mode: 'remote', profile: 'neo', targetProfile: 'neo' })
    setSessions([row({ connection_id: 'gw-A', id: heldId, last_read_at: 10, message_count: 4, profile: 'neo', unread: true })])
    setSelectedStoredSessionId(heldId)
    forgetSessionOwnerHintsForSession(heldId)
    window.dispatchEvent(new Event('focus'))
    await settle()
    expect(patch).not.toHaveBeenCalled()
  })

  it('invalidates prior explicit scope on deselect even while an overlay hides the chat', async () => {
    setSessions([
      row({ connection_id: 'gw-A', last_read_at: 10, message_count: 4, profile: 'neo', unread: true }),
      row({ connection_id: 'gw-B', last_read_at: 10, message_count: 4, profile: 'neo', unread: true })
    ])
    $routeOverlayOpen.set(true)
    setSessionOwnerHint(id, { connectionId: 'gw-A', mode: 'remote', profile: 'neo', targetProfile: 'neo' })
    setSelectedStoredSessionId(id)

    // Deselect while overlay keeps visibility signature false:false, drop hint, then reopen without hint.
    setSelectedStoredSessionId(null)
    forgetSessionOwnerHintsForSession(id)
    setSelectedStoredSessionId(id)
    $routeOverlayOpen.set(false)
    await settle()
    expect(patch).not.toHaveBeenCalled()
  })

  it('blocks lineage-aliased rows when a lineage sibling holds a pending or failed confirmation', async () => {
    const rootId = `chat-${++chat}`
    const midId = `chat-${++chat}`
    const tipId = `chat-${++chat}`
    const tilePane = `session-tile:${rootId}`
    const gate = deferred<SessionOpenConfirmationVerdict>()
    holdSubmitsUntilConfirmed(midId, gate.promise, { connectionId: 'gw-B', targetProfile: 'neo' })
    $sessionTiles.set([
      {
        id: 't-lin',
        ownerProfile: 'neo',
        ownerRoute: { connectionId: 'gw-B', mode: 'remote', profile: 'neo', targetProfile: 'neo' },
        storedSessionId: rootId
      } as never
    ])
    setSessions([
      row({
        _lineage_ids: [rootId, midId, tipId],
        _lineage_root_id: rootId,
        connection_id: 'gw-B',
        id: tipId,
        last_read_at: 10,
        message_count: 4,
        profile: 'neo',
        unread: true
      })
    ])
    front(tilePane, tilePane)
    noteActiveTreeGroup('main')
    await settle()
    expect(patch).not.toHaveBeenCalled()

    // Confirmation resolves on midId -> now tipId on gw-B can be read.
    gate.resolve({ sessionId: midId, status: 'confirmed' })
    await settle()
    expect(patch).toHaveBeenCalledTimes(1)
    expect(patch).toHaveBeenCalledWith(tipId, false, { connectionId: 'gw-B', profile: 'neo' })
  })

  it('narrows partial connection-only scope to the validated unheld row instead of PATCHing a held sibling profile', async () => {
    const gateAlpha = deferred<SessionOpenConfirmationVerdict>()
    holdSubmitsUntilConfirmed(id, gateAlpha.promise, { connectionId: 'gw-B', targetProfile: 'alpha' })
    setSessions([
      row({ connection_id: 'gw-B', last_read_at: 0, message_count: 4, profile: 'alpha', unread: true }),
      row({ connection_id: 'gw-B', last_read_at: 0, message_count: 4, profile: 'neo', unread: true })
    ])
    $routeOverlayOpen.set(true)
    $selectedStoredSessionId.set(id)
    readOpenedChat(id, { connectionId: 'gw-B' })
    $routeOverlayOpen.set(false)
    await settle()

    expect(patch).toHaveBeenCalledTimes(1)
    expect(patch).toHaveBeenCalledWith(id, false, { connectionId: 'gw-B', profile: 'neo' })
    expect($sessions.get().find(s => s.profile === 'alpha')?.unread).toBe(true)
    expect($sessions.get().find(s => s.profile === 'neo')?.unread).toBe(false)
  })

  it('prevents a legacy profile-only tile from adopting another gateway’s tagged row', async () => {
    const tilePane = `session-tile:${id}`
    setPrimaryGatewayConnection({ connectionId: 'gw-B', mode: 'remote' })
    $sessionTiles.set([{ id: 't-legacy', ownerProfile: 'neo', storedSessionId: id } as never])
    setSessions([row({ connection_id: 'gw-A', last_read_at: 0, message_count: 4, profile: 'neo', unread: true })])
    front('workspace', tilePane)
    noteActiveTreeGroup('main')
    front(tilePane, tilePane)
    await settle()
    expect(patch).not.toHaveBeenCalled()

    // Even without a primary gateway registered, a profile-only tile must not adopt a foreign connection-tagged row.
    setPrimaryGatewayConnection(null)
    window.dispatchEvent(new Event('focus'))
    await settle()
    expect(patch).not.toHaveBeenCalled()
  })

  it('replays a deferred one-shot open for a manually unread row once confirmation resolves confirmed', async () => {
    const gate = deferred<SessionOpenConfirmationVerdict>()
    holdSubmitsUntilConfirmed(id, gate.promise, { connectionId: 'gw-B', targetProfile: 'neo' })
    setSessionOwnerHint(id, { connectionId: 'gw-B', mode: 'remote', profile: 'neo', targetProfile: 'neo' })
    setSessions([
      row({ connection_id: 'gw-A', last_read_at: 0, message_count: 4, profile: 'neo', unread: true }),
      row({ connection_id: 'gw-B', last_read_at: 0, message_count: 4, profile: 'neo', unread: true })
    ])
    setSelectedStoredSessionId(id)
    await settle()
    expect(patch).not.toHaveBeenCalled()

    gate.resolve({ sessionId: id, status: 'confirmed' })
    await settle()
    expect(patch).toHaveBeenCalledTimes(1)
    expect(patch).toHaveBeenCalledWith(id, false, { connectionId: 'gw-B', profile: 'neo' })
    expect($sessions.get().find(s => s.connection_id === 'gw-A')?.unread).toBe(true)
    expect($sessions.get().find(s => s.connection_id === 'gw-B')?.unread).toBe(false)
  })

  it('binds primary owner from a unique listed tagged row so replacing the list with gw-A never PATCHes gw-A', async () => {
    setSessions([row({ connection_id: 'gw-B', last_read_at: 10, message_count: 4, profile: 'neo', unread: true })])
    setSelectedStoredSessionId(id)
    await settle()
    expect(patch).toHaveBeenCalledTimes(1)
    expect(patch).toHaveBeenCalledWith(id, false, { connectionId: 'gw-B', profile: 'neo' })

    // Replace list with gw-A/neo/X without changing selection -> must NOT PATCH gw-A.
    patch.mockClear()
    setSessions([row({ connection_id: 'gw-A', last_read_at: 10, message_count: 6, profile: 'neo', unread: true })])
    window.dispatchEvent(new Event('focus'))
    await settle()
    expect(patch).not.toHaveBeenCalled()

    // Same when gw-B/neo/X is held at open time with ambient connection unset.
    const heldId = `chat-${++chat}`
    const gate = deferred<SessionOpenConfirmationVerdict>()
    holdSubmitsUntilConfirmed(heldId, gate.promise, { connectionId: 'gw-B', targetProfile: 'neo' })
    setSessions([row({ connection_id: 'gw-B', id: heldId, last_read_at: 0, message_count: 4, profile: 'neo', unread: true })])
    setSelectedStoredSessionId(heldId)
    setSessions([row({ connection_id: 'gw-A', id: heldId, last_read_at: 10, message_count: 6, profile: 'neo', unread: true })])
    window.dispatchEvent(new Event('focus'))
    await settle()
    expect(patch).not.toHaveBeenCalled()

    // Restoring gw-B and confirming replays the deferred one-shot open on gw-B only.
    setSessions([row({ connection_id: 'gw-B', id: heldId, last_read_at: 0, message_count: 4, profile: 'neo', unread: true })])
    gate.resolve({ sessionId: heldId, status: 'confirmed' })
    await settle()
    expect(patch).toHaveBeenCalledTimes(1)
    expect(patch).toHaveBeenCalledWith(heldId, false, { connectionId: 'gw-B', profile: 'neo' })
  })

  it('never adopts a pre-existing conflicting gw-A hint on unrelated hint updates or LRU eviction', async () => {
    setSessions([
      row({ connection_id: 'gw-A', last_read_at: 10, message_count: 4, profile: 'neo', unread: true }),
      row({ connection_id: 'gw-B', last_read_at: 10, message_count: 4, profile: 'neo', unread: true })
    ])
    setSessionOwnerHint(id, { connectionId: 'gw-A', mode: 'remote', profile: 'neo', targetProfile: 'neo' })
    $routeOverlayOpen.set(true)
    $selectedStoredSessionId.set(id)
    readOpenedChat(id, { connectionId: 'gw-B', profile: 'neo', targetProfile: 'neo' })
    $routeOverlayOpen.set(false)
    // Unrelated session hint update must NOT cause watcher to adopt gw-A.
    setSessionOwnerHint(`other-${++chat}`, { connectionId: 'gw-C', mode: 'remote', profile: 'neo', targetProfile: 'neo' })
    window.dispatchEvent(new Event('focus'))
    await settle()
    expect(patch).not.toHaveBeenCalledWith(id, false, { connectionId: 'gw-A', profile: 'neo' })
    expect($sessions.get().find(s => s.connection_id === 'gw-A')?.unread).toBe(true)
  })

  it('prevents an untagged unlisted owner stub from adopting a foreign gateway’s tagged row', async () => {
    $unlistedSessionOwnerRows.set([row({ profile: 'neo', unread: false })])
    setSessions([row({ connection_id: 'gw-A', last_read_at: 10, message_count: 4, profile: 'neo', unread: true })])
    setSelectedStoredSessionId(id)
    await settle()
    expect(patch).not.toHaveBeenCalled()
  })

  it('locks connection-only scope to the single validated profile and fails closed when multiple profiles are unheld', async () => {
    const gateAlpha = deferred<SessionOpenConfirmationVerdict>()
    holdSubmitsUntilConfirmed(id, gateAlpha.promise, { connectionId: 'gw-B', targetProfile: 'alpha' })
    setSessions([
      row({ connection_id: 'gw-B', last_read_at: 10, message_count: 4, profile: 'alpha', unread: true }),
      row({ connection_id: 'gw-B', last_read_at: 10, message_count: 4, profile: 'neo', unread: true })
    ])
    $routeOverlayOpen.set(true)
    $selectedStoredSessionId.set(id)
    readOpenedChat(id, { connectionId: 'gw-B' })
    $routeOverlayOpen.set(false)
    await settle()
    expect(patch).toHaveBeenCalledTimes(1)
    expect(patch).toHaveBeenCalledWith(id, false, { connectionId: 'gw-B', profile: 'neo' })

    // Releasing alpha's hold later must NOT sweep alpha on continuing reads.
    patch.mockClear()
    gateAlpha.resolve({ sessionId: id, status: 'confirmed' })
    await settle()
    expect(patch).not.toHaveBeenCalled()
    expect($sessions.get().find(s => s.profile === 'alpha')?.unread).toBe(true)

    // With neither held, a connection-only scope across two profiles fails closed.
    const id2 = `chat-${++chat}`
    setSelectedStoredSessionId(null)
    setSessions([
      row({ connection_id: 'gw-B', id: id2, last_read_at: 10, message_count: 4, profile: 'alpha', unread: true }),
      row({ connection_id: 'gw-B', id: id2, last_read_at: 10, message_count: 4, profile: 'neo', unread: true })
    ])
    $routeOverlayOpen.set(true)
    $selectedStoredSessionId.set(id2)
    readOpenedChat(id2, { connectionId: 'gw-B' })
    $routeOverlayOpen.set(false)
    await settle()
    expect(patch).not.toHaveBeenCalled()
  })

  it('preserves lineage confirmation protection even if a refresh omits _lineage_ids', async () => {
    const rootId = `chat-${++chat}`
    const midId = `chat-${++chat}`
    const tipId = `chat-${++chat}`
    const tilePane = `session-tile:${rootId}`
    const gate = deferred<SessionOpenConfirmationVerdict>()
    holdSubmitsUntilConfirmed(midId, gate.promise, { connectionId: 'gw-B', targetProfile: 'neo' })
    $sessionTiles.set([
      {
        id: 't-lin-refresh',
        ownerProfile: 'neo',
        ownerRoute: { connectionId: 'gw-B', mode: 'remote', profile: 'neo', targetProfile: 'neo' },
        storedSessionId: rootId
      } as never
    ])
    setSessions([
      row({
        _lineage_ids: [rootId, midId, tipId],
        _lineage_root_id: rootId,
        connection_id: 'gw-B',
        id: tipId,
        last_read_at: 10,
        message_count: 4,
        profile: 'neo',
        unread: true
      })
    ])
    front(tilePane, tilePane)
    noteActiveTreeGroup('main')
    await settle()
    expect(patch).not.toHaveBeenCalled()

    // Partial refresh drops _lineage_ids while keeping _lineage_root_id: must STILL stay blocked.
    setSessions([
      row({
        _lineage_root_id: rootId,
        connection_id: 'gw-B',
        id: tipId,
        last_read_at: 10,
        message_count: 6,
        profile: 'neo',
        unread: true
      })
    ])
    await settle()
    expect(patch).not.toHaveBeenCalled()

    gate.resolve({ sessionId: midId, status: 'confirmed' })
    await settle()
    expect(patch).toHaveBeenCalledTimes(1)
    expect(patch).toHaveBeenCalledWith(tipId, false, { connectionId: 'gw-B', profile: 'neo' })
  })

  it('transfers an overlay-queued last_read_at:0 open to deferredHeldOpens when held before visibility returns', async () => {
    setSessionOwnerHint(id, { connectionId: 'gw-B', mode: 'remote', profile: 'neo', targetProfile: 'neo' })
    setSessions([row({ connection_id: 'gw-B', last_read_at: 0, message_count: 4, profile: 'neo', unread: true })])
    $routeOverlayOpen.set(true)
    setSelectedStoredSessionId(id)

    const gate = deferred<SessionOpenConfirmationVerdict>()
    holdSubmitsUntilConfirmed(id, gate.promise, { connectionId: 'gw-B', targetProfile: 'neo' })
    $routeOverlayOpen.set(false)
    await settle()
    expect(patch).not.toHaveBeenCalled()

    gate.resolve({ sessionId: id, status: 'confirmed' })
    await settle()
    expect(patch).toHaveBeenCalledTimes(1)
    expect(patch).toHaveBeenCalledWith(id, false, { connectionId: 'gw-B', profile: 'neo' })
  })

  it('never adopts a concurrently added gw-A hint after 255 unrelated hints LRU-evict gw-B', async () => {
    setSessionOwnerHint(id, { connectionId: 'gw-B', mode: 'remote', profile: 'neo', targetProfile: 'neo' })
    setSessions([
      row({ connection_id: 'gw-A', last_read_at: 10, message_count: 4, profile: 'neo', unread: true }),
      row({ connection_id: 'gw-B', last_read_at: 10, message_count: 4, profile: 'neo', unread: false })
    ])
    setSelectedStoredSessionId(id)
    await settle()
    expect(patch).not.toHaveBeenCalled()

    // Add conflicting gw-A hint while gw-B is still alive, then push 260 unrelated hints to evict gw-B.
    setSessionOwnerHint(id, { connectionId: 'gw-A', mode: 'remote', profile: 'neo', targetProfile: 'neo' })
    for (let i = 0; i < 260; i += 1) {
      setSessionOwnerHint(`lru-filler-${i}`, { connectionId: 'gw-C', mode: 'remote', profile: 'neo', targetProfile: 'neo' })
    }
    window.dispatchEvent(new Event('focus'))
    await settle()
    expect(patch).not.toHaveBeenCalled()
    expect($sessions.get().find(s => s.connection_id === 'gw-A')?.unread).toBe(true)
  })

  it('never treats a same-mutation or post-eviction LRU eviction as an authoritative owner switch to gw-A', async () => {
    // Case 1: exact 255-filler boundary — adding gw-A/neo/X evicts gw-B/neo/X in the same mutation.
    setSessionOwnerHint(id, { connectionId: 'gw-B', mode: 'remote', profile: 'neo', targetProfile: 'neo' })
    for (let i = 0; i < 255; i += 1) {
      setSessionOwnerHint(`boundary-filler-${i}`, { connectionId: 'gw-C', mode: 'remote', profile: 'neo', targetProfile: 'neo' })
    }
    setSessions([
      row({ connection_id: 'gw-A', last_read_at: 10, message_count: 4, profile: 'neo', unread: true }),
      row({ connection_id: 'gw-B', last_read_at: 10, message_count: 4, profile: 'neo', unread: false })
    ])
    setSelectedStoredSessionId(id)
    await settle()
    expect(patch).not.toHaveBeenCalled()

    // Background hint for gw-A/neo/X arrives and LRU-evicts gw-B/neo/X in the same call -> must NOT PATCH gw-A.
    setSessionOwnerHint(id, { connectionId: 'gw-A', mode: 'remote', profile: 'neo', targetProfile: 'neo' })
    window.dispatchEvent(new Event('focus'))
    await settle()
    expect(patch).not.toHaveBeenCalled()
    expect($sessions.get().find(s => s.connection_id === 'gw-A')?.unread).toBe(true)

    // Case 2: 256 unrelated fillers evict gw-B first, THEN a background hint for gw-A arrives -> still must NOT PATCH gw-A.
    const id2 = `chat-${++chat}`
    setSelectedStoredSessionId(null)
    setSessionOwnerHint(id2, { connectionId: 'gw-B', mode: 'remote', profile: 'neo', targetProfile: 'neo' })
    setSessions([
      row({ connection_id: 'gw-A', id: id2, last_read_at: 10, message_count: 4, profile: 'neo', unread: true }),
      row({ connection_id: 'gw-B', id: id2, last_read_at: 10, message_count: 4, profile: 'neo', unread: false })
    ])
    setSelectedStoredSessionId(id2)
    await settle()
    for (let i = 0; i < 256; i += 1) {
      setSessionOwnerHint(`post-evict-filler-${i}`, { connectionId: 'gw-C', mode: 'remote', profile: 'neo', targetProfile: 'neo' })
    }
    setSessionOwnerHint(id2, { connectionId: 'gw-A', mode: 'remote', profile: 'neo', targetProfile: 'neo' })
    window.dispatchEvent(new Event('focus'))
    await settle()
    expect(patch).not.toHaveBeenCalled()
    expect($sessions.get().find(s => s.id === id2 && s.connection_id === 'gw-A')?.unread).toBe(true)
  })

  it('binds connection-only scope to the sole held profile so a later unread sibling profile is never PATCHed', async () => {
    const gateNeo = deferred<SessionOpenConfirmationVerdict>()
    holdSubmitsUntilConfirmed(id, gateNeo.promise, { connectionId: 'gw-B', targetProfile: 'neo' })
    setSessions([row({ connection_id: 'gw-B', last_read_at: 0, message_count: 4, profile: 'neo', unread: true })])
    $selectedStoredSessionId.set(id)
    readOpenedChat(id, { connectionId: 'gw-B' })
    await settle()
    expect(patch).not.toHaveBeenCalled()

    // Unread sibling profile arrives on the same connection: must NOT be PATCHed.
    setSessions([
      row({ connection_id: 'gw-B', last_read_at: 0, message_count: 4, profile: 'neo', unread: true }),
      row({ connection_id: 'gw-B', last_read_at: 10, message_count: 4, profile: 'alpha', unread: true })
    ])
    await settle()
    expect(patch).not.toHaveBeenCalled()
    expect($sessions.get().find(s => s.profile === 'alpha')?.unread).toBe(true)

    // Confirming gw-B/neo reads ONLY gw-B/neo and leaves gw-B/alpha unread.
    gateNeo.resolve({ sessionId: id, status: 'confirmed' })
    await settle()
    expect(patch).toHaveBeenCalledTimes(1)
    expect(patch).toHaveBeenCalledWith(id, false, { connectionId: 'gw-B', profile: 'neo' })
    expect($sessions.get().find(s => s.profile === 'alpha')?.unread).toBe(true)
    expect($sessions.get().find(s => s.profile === 'neo')?.unread).toBe(false)
  })

  it('preserves ambient remote untagged replies with a B/default hint and legacy profile-only tiles with untagged rows', async () => {
    $connection.set({ connectionId: 'gw-B', mode: 'remote', profile: 'default' } as never)
    setSessionOwnerHint(id, { connectionId: 'gw-B', mode: 'remote', profile: 'default' })
    setSessions([row({ last_read_at: 10, message_count: 4, profile: 'default', unread: false })])
    setSelectedStoredSessionId(id)
    await settle()
    expect(patch).not.toHaveBeenCalled()

    // Subsequent untagged B/default reply must be marked read.
    setSessions([row({ last_read_at: 10, message_count: 5, profile: 'default', unread: true })])
    await settle()
    expect(patch).toHaveBeenCalledTimes(1)
    expect(patch).toHaveBeenCalledWith(id, false, 'default')

    // Legacy profile-only tile with proven connection ($connection on gw-B/neo) + untagged matching row must also read.
    patch.mockClear()
    const tileId = `chat-${++chat}`
    const tilePane = `session-tile:${tileId}`
    $connection.set({ connectionId: 'gw-B', mode: 'remote', profile: 'neo' } as never)
    $sessionTiles.set([{ id: 't-legacy-untagged', ownerProfile: 'neo', storedSessionId: tileId } as never])
    setSessions([row({ id: tileId, last_read_at: 0, message_count: 4, profile: 'neo', unread: true })])
    front('workspace', tilePane)
    noteActiveTreeGroup('main')
    front(tilePane, tilePane)
    await settle()
    expect(patch).toHaveBeenCalledTimes(1)
    expect(patch).toHaveBeenCalledWith(tileId, false, { connectionId: 'gw-B', profile: 'neo' })
  })
})
