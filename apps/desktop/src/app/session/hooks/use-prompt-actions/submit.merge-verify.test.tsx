import { act, cleanup, renderHook } from '@testing-library/react'
import { afterEach, beforeEach, expect, it, vi } from 'vitest'

import { en } from '@/i18n/en'
import { createClientSessionState } from '@/lib/chat-runtime'
import { clearPerfTraces, getPerfTraces } from '@/lib/perf-trace'
import { $activeGatewayProfile } from '@/store/profile'
import { $connection, $sessions, $turnStartedAt } from '@/store/session'
import {
  clearSessionOpenConfirmation,
  holdSubmitsUntilConfirmed,
  type SessionOpenConfirmationVerdict
} from '@/store/session-open-confirmation'
import { $sessionStates } from '@/store/session-states'

import type { SessionCreateOverrides } from '../use-session-actions/create-overrides'

import { useSubmitPrompt } from './submit'
import type { GatewayRequest } from './utils'

vi.mock('@/store/gateway', async original => ({
  ...(await original<Record<string, unknown>>()),
  retainGatewayForSessionTurn: vi.fn(async () => () => undefined)
}))

type ClientSessionState = ReturnType<typeof createClientSessionState>

const bridge = window as unknown as { hermesDesktop?: unknown }
const HOLD_SCOPE_LOCAL = { connectionId: 'local', profile: 'default', targetProfile: 'default' }

function deferred<T>() {
  let resolve!: (value: T) => void
  let reject!: (reason?: unknown) => void
  const promise = new Promise<T>((res, rej) => {
    resolve = res
    reject = rej
  })

  return { promise, reject, resolve }
}

beforeEach(() => {
  window.localStorage.clear()
  $sessions.set([])
  $sessionStates.set({})
  $connection.set({
    authMode: 'none',
    baseUrl: 'http://127.0.0.1:8080',
    connectionId: 'local',
    mode: 'local',
    profile: 'default',
    token: '',
    wsUrl: 'ws://127.0.0.1:8080/ws'
  } as never)
  $activeGatewayProfile.set('default')
  $turnStartedAt.set(null)
  clearPerfTraces()
  clearSessionOpenConfirmation()
})

afterEach(() => {
  cleanup()
  vi.restoreAllMocks()
  clearPerfTraces()
  clearSessionOpenConfirmation()
  delete bridge.hermesDesktop
})

function buildExistingChatDeps(options?: {
  requestGateway?: GatewayRequest
  runtimeMap?: Array<[string, string]>
  activeSessionId?: string | null
  selectedStoredSessionId?: string | null
  routedStoredSessionId?: string | null
}) {
  const states = new Map<string, ClientSessionState>()
  const runtimeMap = new Map<string, string>(options?.runtimeMap ?? [['stored-a', 'rt-a']])
  const requestGateway =
    options?.requestGateway ??
    (vi.fn(async (_method: string, params?: Record<string, unknown>) => ({
      session_id: params?.session_id ?? 'rt-a',
      status: 'started',
      submission_id: params?.submission_id
    })) as unknown as GatewayRequest)

  const deps = {
    activeSessionIdRef: { current: options?.activeSessionId !== undefined ? options.activeSessionId : 'rt-a' },
    selectedStoredSessionIdRef: {
      current: options?.selectedStoredSessionId !== undefined ? options.selectedStoredSessionId : 'stored-a'
    },
    busyRef: { current: false },
    copy: en.desktop,
    createBackendSessionForSend: vi.fn(async () => null),
    getRoutedStoredSessionId: () => options?.routedStoredSessionId ?? null,
    getRuntimeIdForStoredSession: (id: string) => runtimeMap.get(id) ?? null,
    getRouteToken: () => 'session:stored-a',
    requestGateway,
    runtimeIdByStoredSessionIdRef: { current: runtimeMap },
    resumeStoredSession: vi.fn(),
    syncAttachmentsForSubmit: vi.fn(async (sessionId: string, attachments) => ({ sessionId, attachments })),
    updateSessionState: vi.fn((sid: string, updater: (s: ClientSessionState) => ClientSessionState) => {
      const next = updater(states.get(sid) ?? createClientSessionState())
      states.set(sid, next)

      return next
    })
  }

  return { deps, requestGateway: requestGateway as GatewayRequest & ReturnType<typeof vi.fn>, states }
}

it('1. accepted plain send: immediate Enter-task wire ordering before journal ACK + perf-trace accepted', async () => {
  const writes: Array<[string, null | string]> = []
  let landWrite: () => void = () => undefined

  bridge.hermesDesktop = {
    preparedSubmissions: {
      read: vi.fn(async () => '{}'),
      update: vi.fn((key: string, value: null | string) => {
        writes.push([key, value])

        return value === null ? Promise.resolve() : new Promise<void>(resolve => (landWrite = resolve))
      })
    }
  }

  const { deps, requestGateway } = buildExistingChatDeps()
  const { result } = renderHook(() => useSubmitPrompt(deps as never))

  const sent = result.current('plain immediate', { composerScope: 'stored-a' })

  // Synchronously on wire in Enter task, before journal ACK.
  expect(requestGateway.mock.calls.filter(([m]) => m === 'prompt.submit')).toHaveLength(1)
  expect(getPerfTraces().filter(t => t.kind === 'prompt-send')).toHaveLength(1)
  expect(getPerfTraces()[0].accepted).toBe(false)

  await act(async () => {
    for (let i = 0; i < 20; i += 1) {
      await Promise.resolve()
    }
  })
  expect(writes.map(([, v]) => v === null)).toEqual([false])

  await act(async () => {
    landWrite()
    await expect(sent).resolves.toBe(true)
  })

  expect(writes.map(([, v]) => v === null)).toEqual([false, true])
  const traces = getPerfTraces().filter(t => t.kind === 'prompt-send')
  expect(traces).toHaveLength(1)
  expect(traces[0].accepted).toBe(true)
  expect(traces[0].runtimeId).toBe('rt-a')
  expect(traces[0].sessionId).toBe('stored-a')
})

it('2. accepted new-chat submit: prompt.submit precedes heldCreatedView.publish and accepts perf-trace', async () => {
  const ENTER = 2_000_000
  let now = ENTER
  vi.spyOn(Date, 'now').mockImplementation(() => now)

  const states = new Map<string, ClientSessionState>()
  const activeSessionIdRef = { current: null as string | null }
  const selectedStoredSessionIdRef = { current: null as string | null }
  let submitsAtPublish = -1
  let published = 0

  const requestGateway = vi.fn(async (_method: string, params?: Record<string, unknown>) => ({
    session_id: 'rt-new',
    status: 'started',
    submission_id: params?.submission_id
  })) as unknown as GatewayRequest & ReturnType<typeof vi.fn>

  const deps = {
    activeSessionIdRef,
    selectedStoredSessionIdRef,
    busyRef: { current: false },
    copy: en.desktop,
    createBackendSessionForSend: vi.fn(async (_preview: string, overrides?: SessionCreateOverrides) => {
      now = ENTER + 1_500
      activeSessionIdRef.current = 'rt-new'
      selectedStoredSessionIdRef.current = 'stored-new'
      states.set('rt-new', createClientSessionState('stored-new'))
      overrides?.holdViewPublish?.(
        () => {
          overrides.onRuntimeCreated?.('rt-new', 'stored-new')
          submitsAtPublish = requestGateway.mock.calls.filter(([m]) => m === 'prompt.submit').length
          published += 1

          return true
        },
        () => undefined
      )

      return 'rt-new'
    }),
    getRoutedStoredSessionId: () => null,
    getRuntimeIdForStoredSession: (id: string) => (id === 'stored-new' ? 'rt-new' : null),
    getRouteToken: () => 'new-route',
    requestGateway,
    runtimeIdByStoredSessionIdRef: { current: new Map<string, string>() },
    resumeStoredSession: vi.fn(),
    syncAttachmentsForSubmit: vi.fn(async (sid: string, atts) => ({ sessionId: sid, attachments: atts })),
    updateSessionState: vi.fn((sid: string, updater: (s: ClientSessionState) => ClientSessionState) => {
      const next = updater(states.get(sid) ?? createClientSessionState())
      states.set(sid, next)

      return next
    })
  }

  const { result } = renderHook(() => useSubmitPrompt(deps as never))

  await act(async () => {
    await expect(result.current('hello new chat', { composerScope: null })).resolves.toBe(true)
  })

  expect(published).toBe(1)
  expect(submitsAtPublish).toBe(1)
  expect(states.get('rt-new')?.turnStartedAt).toBe(ENTER)
  const traces = getPerfTraces().filter(t => t.kind === 'prompt-send')
  expect(traces).toHaveLength(1)
  expect(traces[0].accepted).toBe(true)
  expect(traces[0].runtimeId).toBe('rt-new')
  expect(traces[0].sessionId).toBe('stored-new')
})

it('3. aborted new-chat submit on chat switch: abandons heldCreatedView, zero submits, discards perf-trace', async () => {
  const activeSessionIdRef = { current: null as string | null }
  const selectedStoredSessionIdRef = { current: null as string | null }
  let routeToken = 'new-route'
  let published = 0
  let abandoned = 0

  const requestGateway = vi.fn(async () => ({ session_id: 'rt-new', status: 'started' })) as unknown as GatewayRequest &
    ReturnType<typeof vi.fn>

  const deps = {
    activeSessionIdRef,
    selectedStoredSessionIdRef,
    busyRef: { current: false },
    copy: en.desktop,
    createBackendSessionForSend: vi.fn(async (_preview: string, overrides?: SessionCreateOverrides) => {
      activeSessionIdRef.current = 'rt-new'
      selectedStoredSessionIdRef.current = 'stored-new'
      overrides?.holdViewPublish?.(
        () => {
          published += 1

          return true
        },
        () => {
          abandoned += 1
        }
      )
      await Promise.resolve()
      activeSessionIdRef.current = 'rt-other'
      selectedStoredSessionIdRef.current = 'stored-other'
      routeToken = 'session:stored-other'

      return 'rt-new'
    }),
    getRoutedStoredSessionId: () => null,
    getRuntimeIdForStoredSession: (id: string) => (id === 'stored-new' ? 'rt-new' : null),
    getRouteToken: () => routeToken,
    requestGateway,
    runtimeIdByStoredSessionIdRef: { current: new Map<string, string>() },
    resumeStoredSession: vi.fn(),
    syncAttachmentsForSubmit: vi.fn(async (sid: string, atts) => ({ sessionId: sid, attachments: atts })),
    updateSessionState: vi.fn((_sid: string, updater: (s: ClientSessionState) => ClientSessionState) =>
      updater(createClientSessionState())
    )
  }

  const { result } = renderHook(() => useSubmitPrompt(deps as never))

  await act(async () => {
    await expect(result.current('aborted new chat')).resolves.toBe(false)
  })

  expect(published).toBe(0)
  expect(abandoned).toBe(1)
  expect(requestGateway.mock.calls.filter(([m]) => m === 'prompt.submit')).toHaveLength(0)
  expect(getPerfTraces().filter(t => t.kind === 'prompt-send')).toHaveLength(0)
})

it('4. confirmation hold confirmed -> accepted submit; confirmation hold failed -> aborted submit & discarded trace', async () => {
  const { deps, requestGateway } = buildExistingChatDeps()
  const { result } = renderHook(() => useSubmitPrompt(deps as never))

  // Confirmed path
  const gateOk = deferred<SessionOpenConfirmationVerdict>()
  holdSubmitsUntilConfirmed('stored-a', gateOk.promise, HOLD_SCOPE_LOCAL)

  let okPromise!: Promise<boolean>
  await act(async () => {
    okPromise = result.current('after confirm', { composerScope: 'stored-a' })
    await Promise.resolve()
  })

  expect(requestGateway.mock.calls.filter(([m]) => m === 'prompt.submit')).toHaveLength(0)
  expect(getPerfTraces().filter(t => t.kind === 'prompt-send')).toHaveLength(1)

  await act(async () => {
    gateOk.resolve({ sessionId: 'stored-a', status: 'confirmed' })
    await expect(okPromise).resolves.toBe(true)
  })

  expect(requestGateway.mock.calls.filter(([m]) => m === 'prompt.submit')).toHaveLength(1)
  expect(getPerfTraces().filter(t => t.kind === 'prompt-send' && t.accepted)).toHaveLength(1)

  // Failed path
  clearPerfTraces()
  deps.busyRef.current = false
  const gateFail = deferred<SessionOpenConfirmationVerdict>()
  holdSubmitsUntilConfirmed('stored-a', gateFail.promise, HOLD_SCOPE_LOCAL)

  let failPromise!: Promise<boolean>
  await act(async () => {
    failPromise = result.current('never send', { composerScope: 'stored-a' })
    await Promise.resolve()
  })

  await act(async () => {
    gateFail.resolve({ reason: 'registry mismatch', status: 'failed' })
    await expect(failPromise).resolves.toBe(false)
  })

  expect(requestGateway.mock.calls.filter(([m]) => m === 'prompt.submit')).toHaveLength(1)
  expect(getPerfTraces().filter(t => t.kind === 'prompt-send')).toHaveLength(0)
})

it('5. confirmation redirect with explicit obsolete options.sessionId forces runtimeProvenForTarget and resumes new tip', async () => {
  const calls: Array<{ method: string; params?: Record<string, unknown> }> = []
  const requestGateway = vi.fn(async (method: string, params?: Record<string, unknown>) => {
    calls.push({ method, params })
    if (method === 'session.resume') {
      return { session_id: 'rt-tip-2' }
    }

    return { session_id: params?.session_id, status: 'started', submission_id: params?.submission_id }
  }) as unknown as GatewayRequest

  // Even if `stored-tip-2` is NOT mapped in runtimeIdByStoredSessionIdRef and caller passed explicit `sessionId: 'rt-a'`,
  // confirmationRedirected must override explicit runtime authority and resume `stored-tip-2` -> `rt-tip-2`.
  const { deps } = buildExistingChatDeps({
    requestGateway,
    runtimeMap: [['stored-a', 'rt-a']]
  })

  const { result } = renderHook(() => useSubmitPrompt(deps as never))
  const gate = deferred<SessionOpenConfirmationVerdict>()
  holdSubmitsUntilConfirmed('stored-a', gate.promise, HOLD_SCOPE_LOCAL)

  let sendPromise!: Promise<boolean>
  await act(async () => {
    sendPromise = result.current('redirected explicit', {
      sessionId: 'rt-a',
      storedSessionId: 'stored-a',
      submission_id: 'sub-redir-explicit'
    })
    await Promise.resolve()
  })

  await act(async () => {
    gate.resolve({ sessionId: 'stored-tip-2', status: 'redirected' })
    await expect(sendPromise).resolves.toBe(true)
  })

  const resumes = calls.filter(c => c.method === 'session.resume')
  const submits = calls.filter(c => c.method === 'prompt.submit')
  expect(resumes.map(c => c.params?.session_id)).toEqual(['stored-tip-2'])
  expect(submits).toHaveLength(1)
  expect(submits[0].params?.session_id).toBe('rt-tip-2')
  expect(submits[0].params?.submission_id).toBe('sub-redir-explicit')
  const traces = getPerfTraces().filter(t => t.kind === 'prompt-send')
  expect(traces).toHaveLength(1)
  expect(traces[0].accepted).toBe(true)
  expect(traces[0].sessionId).toBe('stored-tip-2')
  expect(traces[0].runtimeId).toBe('rt-tip-2')
})

it('6. busy-retry latched confirmation hold stops retry fail-closed and discards perf-trace', async () => {
  vi.useFakeTimers()

  try {
    let attempts = 0
    const requestGateway = vi.fn(async (method: string) => {
      if (method === 'prompt.submit') {
        attempts += 1
        if (attempts === 1) {
          const failedGate = deferred<SessionOpenConfirmationVerdict>()
          holdSubmitsUntilConfirmed('stored-a', failedGate.promise, HOLD_SCOPE_LOCAL)
          failedGate.resolve({ reason: 'hold failed during retry', status: 'failed' })
          throw new Error('session busy')
        }
      }

      return { session_id: 'rt-a', status: 'started' }
    }) as unknown as GatewayRequest

    const { deps } = buildExistingChatDeps({ requestGateway })
    const { result } = renderHook(() => useSubmitPrompt(deps as never))

    let sendPromise!: Promise<boolean>
    await act(async () => {
      sendPromise = result.current('retry fenced', { composerScope: 'stored-a' })
      await Promise.resolve()
    })

    await act(async () => {
      await vi.advanceTimersByTimeAsync(500)
      await expect(sendPromise).resolves.toBe(false)
    })

    expect(attempts).toBe(1)
    expect(getPerfTraces().filter(t => t.kind === 'prompt-send')).toHaveLength(0)
  } finally {
    vi.useRealTimers()
  }
})

it('7. voice_stopped receipt settles true without leaking an accepted perf-trace', async () => {
  const requestGateway = vi.fn(async (_method: string, params?: Record<string, unknown>) => ({
    session_id: 'rt-a',
    submission_id: params?.submission_id,
    voice_stopped: true
  })) as unknown as GatewayRequest

  const { deps } = buildExistingChatDeps({ requestGateway })
  const { result } = renderHook(() => useSubmitPrompt(deps as never))

  await act(async () => {
    await expect(result.current('stop', { composerScope: 'stored-a' })).resolves.toBe(true)
  })

  expect(getPerfTraces().filter(t => t.kind === 'prompt-send')).toHaveLength(0)
})

it('8. failed journal write on non-plain new-chat send publishes created view AND discards perf-trace', async () => {
  bridge.hermesDesktop = {
    preparedSubmissions: {
      read: vi.fn(async () => '{}'),
      update: vi.fn(async () => {
        throw new Error('ENOSPC')
      })
    }
  }

  const activeSessionIdRef = { current: null as string | null }
  const selectedStoredSessionIdRef = { current: null as string | null }
  let published = 0

  const requestGateway = vi.fn(async () => ({ session_id: 'rt-new', status: 'started' })) as unknown as GatewayRequest &
    ReturnType<typeof vi.fn>

  const deps = {
    activeSessionIdRef,
    selectedStoredSessionIdRef,
    busyRef: { current: false },
    copy: en.desktop,
    createBackendSessionForSend: vi.fn(async (_preview: string, overrides?: SessionCreateOverrides) => {
      activeSessionIdRef.current = 'rt-new'
      selectedStoredSessionIdRef.current = 'stored-new'
      overrides?.holdViewPublish?.(
        () => {
          published += 1

          return true
        },
        () => undefined
      )

      return 'rt-new'
    }),
    getRoutedStoredSessionId: () => null,
    getRuntimeIdForStoredSession: (id: string) => (id === 'stored-new' ? 'rt-new' : null),
    getRouteToken: () => 'new-route',
    requestGateway,
    runtimeIdByStoredSessionIdRef: { current: new Map<string, string>() },
    resumeStoredSession: vi.fn(),
    syncAttachmentsForSubmit: vi.fn(async (sid: string, atts) => ({ sessionId: sid, attachments: atts })),
    updateSessionState: vi.fn((_sid: string, updater: (s: ClientSessionState) => ClientSessionState) =>
      updater(createClientSessionState())
    )
  }

  const { result } = renderHook(() => useSubmitPrompt(deps as never))

  await act(async () => {
    await expect(result.current('with note', { agentNote: 'ctx', composerScope: null })).resolves.toBe(false)
  })

  expect(requestGateway.mock.calls.filter(([m]) => m === 'prompt.submit')).toHaveLength(0)
  expect(published).toBe(1)
  expect(getPerfTraces().filter(t => t.kind === 'prompt-send')).toHaveLength(0)
})
