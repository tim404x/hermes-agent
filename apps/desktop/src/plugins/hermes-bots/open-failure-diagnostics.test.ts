import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import type * as RoutingModule from './routing'
import type { RosterRow } from './types'

const { ackStoredSessionIdMock, hostMock, requestForBotMock } = vi.hoisted(() => ({
  ackStoredSessionIdMock: vi.fn(),
  hostMock: {
    ensureAgent: vi.fn(),
    focusOpenWorkspaceSession: undefined as undefined | ReturnType<typeof vi.fn>,
    navigate: vi.fn(),
    notify: vi.fn(),
    openSession: vi.fn(),
    prepareUserOpen: vi.fn(),
    request: vi.fn(),
    state: {
      busy: { get: () => false },
      connectionId: { get: () => 'local' },
      focusedSessionOwner: null,
      focusedStoredSessionId: { get: () => null as null | string },
      profile: { get: () => 'default' }
    }
  },
  requestForBotMock: vi.fn()
}))

vi.mock('@hermes/plugin-sdk', async () => {
  const { atom } = await import('nanostores')

  return {
    BOT_CHAT_SESSION_HYDRATION_TIMEOUT_MS: 15_000,
    ackStoredSessionId: ackStoredSessionIdMock,
    atom,
    haptic: vi.fn(),
    host: hostMock,
    markSessionUnreadFinished: vi.fn(),
    queryClient: { invalidateQueries: vi.fn() },
    useQuery: vi.fn(),
    useValue: vi.fn()
  }
})

vi.mock('./routing', async importOriginal => {
  const actual = await importOriginal<typeof RoutingModule>()

  return {
    ...actual,
    botConnectionRoute: () => null,
    requestForBot: requestForBotMock
  }
})

vi.mock('./group-chat', async () => {
  const { atom } = await import('nanostores')

  return { $groupChats: atom({}), $groupChatWorkspace: atom<null | string>(null) }
})
vi.mock('./group-chat-view', () => ({ openGroupChat: vi.fn() }))
vi.mock('./group-membership', () => ({ liveGroupChatNames: () => [] }))
vi.mock('./group-panes', () => ({ closeGroupChatMainTab: vi.fn(), groupOpenOrigin: () => 'name' }))

const BOT: RosterRow = {
  canonical_session: { id: 'chat-1', resolved_id: 'chat-1' },
  connectionId: 'local',
  name: 'alpha',
  sourceScoped: true
}

function parseLoggedFailure(call: unknown[] | undefined): Record<string, unknown> {
  expect(call).toHaveLength(1)
  const message = call?.[0]
  expect(typeof message).toBe('string')
  expect((message as string).startsWith('[hermes-bots] bot open failed ')).toBe(true)

  return JSON.parse((message as string).slice('[hermes-bots] bot open failed '.length)) as Record<string, unknown>
}

describe('openRosterBot structured failure diagnostics', () => {
  let consoleErrorSpy: ReturnType<typeof vi.spyOn>

  beforeEach(() => {
    vi.clearAllMocks()
    hostMock.focusOpenWorkspaceSession = undefined
    hostMock.state.focusedStoredSessionId.get = () => null
    hostMock.ensureAgent.mockReset()
    hostMock.ensureAgent.mockResolvedValue(undefined)
    hostMock.openSession.mockReset()
    hostMock.openSession.mockResolvedValue(undefined)
    hostMock.prepareUserOpen.mockReset()
    hostMock.prepareUserOpen.mockResolvedValue(undefined)
    requestForBotMock.mockResolvedValue({ sessions: [{ id: 'chat-1', message_count: 2, title: 'Bot Chat' }] })
    consoleErrorSpy = vi.spyOn(console, 'error').mockImplementation(() => undefined)
  })

  afterEach(() => {
    consoleErrorSpy.mockRestore()
  })

  it('serializes correlationId, phase=prepare_source, botKey, elapsedMs, and error into a single string without acking unread', async () => {
    hostMock.ensureAgent.mockRejectedValueOnce(new Error('ECONNREFUSED 127.0.0.1:9119'))
    const { openRosterBot } = await import('./roster-actions')

    await expect(openRosterBot(BOT, { label: 'Alpha' })).resolves.toBe(false)

    const diag = parseLoggedFailure(consoleErrorSpy.mock.calls[0])
    expect(diag).toMatchObject({
      botKey: 'local::alpha',
      correlationId: expect.stringMatching(/^bot-open-\d+-/),
      elapsedMs: expect.any(Number),
      error: 'ECONNREFUSED 127.0.0.1:9119',
      phase: 'prepare_source'
    })
    expect(ackStoredSessionIdMock).not.toHaveBeenCalled()
    expect(hostMock.notify).toHaveBeenCalledTimes(1)
  })

  it('logs phase=list_canonical in string form and leaves unread unacknowledged when lookup fails', async () => {
    requestForBotMock.mockRejectedValueOnce(new Error('gateway not ready'))
    const { openRosterBot } = await import('./roster-actions')

    await expect(openRosterBot(BOT, { label: 'Alpha' })).resolves.toBe(false)

    const diag = parseLoggedFailure(consoleErrorSpy.mock.calls[0])
    expect(diag).toMatchObject({
      botKey: 'local::alpha',
      correlationId: expect.stringMatching(/^bot-open-\d+-/),
      elapsedMs: expect.any(Number),
      error: expect.stringContaining('gateway not ready'),
      phase: 'list_canonical'
    })
    expect(ackStoredSessionIdMock).not.toHaveBeenCalled()
    expect(hostMock.notify).toHaveBeenCalledTimes(1)
  })

  it('logs phase=open_session with unique correlationIds, redacts secrets, bounds error text, and only acks unread after open succeeds', async () => {
    const oversizedSecretError =
      `Authorization: Bearer super-secret-jwt wss://user:pass@host/api/ws?token=abc123&profile=alpha ` +
      `sk-proj-1234567890abcdef ` +
      'x'.repeat(500)
    hostMock.openSession
      .mockRejectedValueOnce(new Error(oversizedSecretError))
      .mockRejectedValueOnce(new Error('hydration timed out again'))
    const { openRosterBot } = await import('./roster-actions')

    await expect(openRosterBot(BOT, { label: 'Alpha' })).resolves.toBe(false)
    await expect(openRosterBot(BOT, { label: 'Alpha' })).resolves.toBe(false)

    expect(ackStoredSessionIdMock).not.toHaveBeenCalled()
    expect(consoleErrorSpy).toHaveBeenCalledTimes(2)
    const firstDiag = parseLoggedFailure(consoleErrorSpy.mock.calls[0])
    const secondDiag = parseLoggedFailure(consoleErrorSpy.mock.calls[1])

    expect(firstDiag).toMatchObject({
      botKey: 'local::alpha',
      elapsedMs: expect.any(Number),
      phase: 'open_session'
    })
    const firstError = String(firstDiag.error)
    expect(firstError.length).toBeLessThanOrEqual(300)
    expect(firstError).not.toContain('super-secret-jwt')
    expect(firstError).not.toContain('user:pass')
    expect(firstError).not.toContain('abc123')
    expect(firstError).not.toContain('sk-proj-1234567890abcdef')
    expect(firstError).toContain('[redacted]')
    expect(firstError.endsWith('\u2026')).toBe(true)

    expect(secondDiag).toMatchObject({
      botKey: 'local::alpha',
      elapsedMs: expect.any(Number),
      error: 'hydration timed out again',
      phase: 'open_session'
    })
    expect(firstDiag.correlationId).not.toBe(secondDiag.correlationId)

    // Once open succeeds, persisted unread state is acknowledged.
    await expect(openRosterBot(BOT, { label: 'Alpha' })).resolves.toBe(true)
    expect(ackStoredSessionIdMock).toHaveBeenCalledWith('chat-1', 'alpha')
  })

  it('navigates to the replacement tip and updates $openBotChat if background refresh detects compression rotated the focused tile', async () => {
    const staleRosterBot: RosterRow = {
      canonical_session: { id: 'root-1', resolved_id: 'tip-1' },
      connectionId: 'local',
      name: 'alpha',
      sourceScoped: true
    }

    hostMock.focusOpenWorkspaceSession = vi.fn((_ownerKey: string, probe?: unknown, onlyIds?: readonly string[]) => {
      if (onlyIds?.includes('tip-1')) {
        hostMock.state.focusedStoredSessionId.get = () => 'tip-1'

        return 'tip-1'
      }

      // Discard-only probe during openStoredBotChat: tip-1 is stale once tip-2 exists.
      if (typeof probe === 'function') {
        const isStale = (probe as (tile: { storedSessionId: string; workspaceTabTitle?: string }) => boolean)({
          storedSessionId: 'tip-1',
          workspaceTabTitle: 'Bot Chat'
        })

        if (isStale) {
          hostMock.state.focusedStoredSessionId.get = () => 'fallback-other-chat'
        }
      }

      return null
    })

    // Gateway now reports compression advanced lineage tip from tip-1 -> tip-2.
    requestForBotMock.mockResolvedValue({
      sessions: [{ id: 'root-1', message_count: 4, resolved_id: 'tip-2', root_title: 'Bot Chat', title: 'Bot Chat' }]
    })

    const { $openBotChat } = await import('./bot-state')
    const { openRosterBot } = await import('./roster-actions')

    await expect(openRosterBot(staleRosterBot, { intent: 'tab', label: 'Alpha' })).resolves.toBe(true)

    // Let the async background refresh + replacement-tip navigation settle.
    await vi.waitFor(() => {
      expect($openBotChat.get()).toEqual({
        key: 'local::alpha',
        openedRegistryId: 'root-1',
        openedSessionId: 'tip-2'
      })
    })

    // First host.openSession was background refreshInPlace; second navigated explicitly to tip-2.
    expect(hostMock.openSession).toHaveBeenCalledWith(
      'tip-2',
      expect.objectContaining({
        awaitHydration: true,
        intent: 'tab',
        workspaceMode: 'bots'
      })
    )
    const navigatingCall = hostMock.openSession.mock.calls.find(
      ([sid, opts]) => sid === 'tip-2' && !(opts as { refreshInPlace?: boolean })?.refreshInPlace
    )
    expect(navigatingCall).toBeDefined()
    expect(ackStoredSessionIdMock).toHaveBeenCalledWith('tip-2', 'alpha')
  })

  it('does not navigate to a replacement tip when a newer click superseded the fronted click', async () => {
    const staleRosterBot: RosterRow = {
      canonical_session: { id: 'root-1', resolved_id: 'tip-1' },
      connectionId: 'local',
      name: 'alpha',
      sourceScoped: true
    }

    hostMock.focusOpenWorkspaceSession = vi.fn((_ownerKey: string, _probe?: unknown, onlyIds?: readonly string[]) => {
      if (onlyIds?.includes('tip-1')) {
        hostMock.state.focusedStoredSessionId.get = () => 'tip-1'

        return 'tip-1'
      }

      return null
    })

    let resolveList!: (value: unknown) => void
    requestForBotMock.mockImplementationOnce(
      () =>
        new Promise(resolve => {
          resolveList = resolve
        })
    )

    const { $openBotChat } = await import('./bot-state')
    const { openRosterBot } = await import('./roster-actions')
    const { bumpBotOpenGeneration } = await import('./shared')

    await expect(openRosterBot(staleRosterBot, { label: 'Alpha' })).resolves.toBe(true)

    // User clicks another bot / group before the background refresh returns.
    bumpBotOpenGeneration()
    $openBotChat.set({ key: 'local::other', openedRegistryId: 'other-root', openedSessionId: 'other-tip' })

    resolveList({
      sessions: [{ id: 'root-1', message_count: 4, resolved_id: 'tip-2', root_title: 'Bot Chat', title: 'Bot Chat' }]
    })
    await Promise.resolve()
    await Promise.resolve()

    expect(hostMock.openSession).not.toHaveBeenCalled()
    expect($openBotChat.get()).toEqual({
      key: 'local::other',
      openedRegistryId: 'other-root',
      openedSessionId: 'other-tip'
    })
  })
})
