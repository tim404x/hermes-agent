// @vitest-environment jsdom
import { QueryClient } from '@tanstack/react-query'
import { act, cleanup, renderHook } from '@testing-library/react'
import { useRef } from 'react'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import { useComposerSubmit } from '@/app/chat/composer/hooks/use-composer-submit'
import { getLatestSessionMessages, getSession } from '@/hermes'
import { toChatMessages } from '@/lib/chat-messages'
import { resetInFlightTurnJournalStateForTests } from '@/lib/inflight-turn-journal'
import { clearPerfTraces, getPerfTrace, getPerfTraces, startPerfTrace } from '@/lib/perf-trace'
import {
  $composerAttachments,
  clearComposerAttachments,
  type ComposerAttachment
} from '@/store/composer'
import { clearQueuedPrompts, getQueuedPrompts } from '@/store/composer-queue'
import { clearNotifications } from '@/store/notifications'
import {
  $messages,
  $unlistedSessionOwnerRows,
  _resetSessionOwnerHintsForTests,
  setActiveSessionId,
  setAwaitingResponse,
  setBusy,
  setMessages,
  setSelectedStoredSessionId,
  setSessionOwnerHint,
  setSessions,
  setUnlistedSessionOwnerRows
} from '@/store/session'
import {
  clearSessionOpenConfirmation,
  holdSubmitsUntilConfirmed,
  type SessionOpenConfirmationVerdict
} from '@/store/session-open-confirmation'
import { clearAllSessionStates } from '@/store/session-states'
import { makeSessionInfo } from '@/test/session-info'
import type { SessionMessage, SessionResumeResult } from '@/types/hermes'

import { useMessageStream } from './use-message-stream'
import { usePromptActions } from './use-prompt-actions'
import { useSubmitPrompt } from './use-prompt-actions/submit'
import { useSessionActions } from './use-session-actions'
import { createPersistedDisplayTranscriptProvenance } from './use-session-actions/transcript-provenance'
import { probeStoredSession } from './use-session-actions/utils'
import { useSessionStateCache } from './use-session-state-cache'

const { routedGatewaySpy } = vi.hoisted(() => ({
  routedGatewaySpy: vi.fn()
}))

vi.mock('@/hermes', async original => ({
  ...(await original<Record<string, unknown>>()),
  getLatestSessionMessages: vi.fn(),
  getSession: vi.fn()
}))

vi.mock('@/store/profile', async original => ({
  ...(await original<Record<string, unknown>>()),
  ensureGatewayAgent: vi.fn().mockResolvedValue(undefined),
  ensureGatewayProfile: vi.fn().mockResolvedValue(undefined)
}))

vi.mock('@/store/gateway', async original => ({
  ...(await original<Record<string, unknown>>()),
  requestGatewayForAgent: (...args: unknown[]) => routedGatewaySpy(...args)
}))

function deferred<T = void>() {
  let resolve!: (value: T) => void
  let reject!: (error: Error) => void

  const promise = new Promise<T>((res, rej) => {
    resolve = res
    reject = rej
  })

  return { promise, reject, resolve }
}

const noop = async () => undefined

const STORED_A = 'bot-a-tip'
const RUNTIME_A = 'rt-bot-a'
const OWNER_A = { connectionId: 'vps', mode: 'remote' as const, profile: 'neo', targetProfile: 'neo' }
const OWNER_B = { connectionId: 'mac', mode: 'remote' as const, profile: 'neo', targetProfile: 'neo' }
const HOLD_SCOPE_A = { connectionId: 'vps', targetProfile: 'neo' }

const HISTORY_A: SessionMessage[] = [
  { content: 'Hello Neo', id: 1, role: 'user', timestamp: 10 },
  { content: 'Ready to go.', id: 2, role: 'assistant', timestamp: 11 }
]

const HISTORY_A_WITH_NEW_TURN: SessionMessage[] = [
  ...HISTORY_A,
  { content: 'Background question', id: 3, role: 'user', timestamp: 12 },
  { content: 'Background answer', id: 4, role: 'assistant', timestamp: 13 }
]

beforeEach(() => {
  vi.clearAllMocks()
  clearPerfTraces()
  clearSessionOpenConfirmation()
  clearAllSessionStates()
  resetInFlightTurnJournalStateForTests()
  _resetSessionOwnerHintsForTests()
  clearNotifications()
  clearComposerAttachments()
  clearQueuedPrompts(STORED_A)
  clearQueuedPrompts('bot-a-tip-2')
  setSessions([])
  setUnlistedSessionOwnerRows([])
  setMessages([])
  setActiveSessionId(null)
  setSelectedStoredSessionId(null)
  setBusy(false)
  setAwaitingResponse(false)
})

afterEach(() => {
  cleanup()
  clearPerfTraces()
  clearSessionOpenConfirmation()
  clearAllSessionStates()
})

describe('warm bot switch parallelization, revision guard, parked hidden row safety, submit/steer holds, and perf trace', () => {
  it('MAJOR #7: probeStoredSession never treats parked hidden row as stale existence/message_count authority and scopes 404 eviction to exact (owner, generation)', async () => {
    const parkedA = makeSessionInfo({
      connection_id: 'vps',
      hidden: true,
      id: STORED_A,
      message_count: 0,
      profile: 'neo',
      title: 'Bot Chat'
    })
    const parkedB = makeSessionInfo({
      connection_id: 'mac',
      hidden: true,
      id: STORED_A,
      message_count: 0,
      profile: 'neo',
      title: 'Bot Chat'
    })

    setUnlistedSessionOwnerRows([parkedA, parkedB])

    // 1. Fresh getSession reveals the previously empty hidden chat now has its first reply (message_count: 2).
    const freshA = makeSessionInfo({
      connection_id: 'vps',
      hidden: true,
      id: STORED_A,
      message_count: 2,
      profile: 'neo',
      title: 'Bot Chat'
    })
    vi.mocked(getSession).mockResolvedValueOnce(freshA)

    const probed = await probeStoredSession(STORED_A, OWNER_A)
    expect(getSession).toHaveBeenCalledTimes(1)
    expect(probed).toEqual({ session: expect.objectContaining({ id: STORED_A, message_count: 2 }), status: 'found' })

    // 2. 404 on Owner B (`mac`) MUST evict ONLY Owner B's parked row, NEVER Owner A's (`vps`)!
    vi.mocked(getSession).mockRejectedValueOnce(new Error('404: Session not found'))
    const goneB = await probeStoredSession(STORED_A, OWNER_B)
    expect(goneB).toEqual({ status: 'gone' })
    expect($unlistedSessionOwnerRows.get().some(row => row.connection_id === 'vps' && row.id === STORED_A)).toBe(true)
    expect($unlistedSessionOwnerRows.get().some(row => row.connection_id === 'mac' && row.id === STORED_A)).toBe(false)
  })

  it('MAJOR #7: empty hidden chat receiving its first reply hydrates cleanly instead of staying stuck blank', async () => {
    const emptyParked = makeSessionInfo({
      connection_id: 'vps',
      hidden: true,
      id: STORED_A,
      message_count: 0,
      profile: 'neo',
      title: 'Bot Chat'
    })
    setUnlistedSessionOwnerRows([emptyParked])

    // Backend now has 2 messages!
    vi.mocked(getSession).mockResolvedValue(
      makeSessionInfo({
        connection_id: 'vps',
        hidden: true,
        id: STORED_A,
        message_count: 2,
        profile: 'neo',
        title: 'Bot Chat'
      })
    )
    vi.mocked(getLatestSessionMessages).mockResolvedValue({
      messages: HISTORY_A,
      session_id: STORED_A
    } as never)

    const requestGateway = vi.fn(async (method: string) => {
      if (method === 'session.resume') {
        return {
          message_count: 2,
          messages: [],
          messages_omitted: true,
          resumed: STORED_A,
          running: false,
          session_id: RUNTIME_A,
          session_key: STORED_A
        }
      }

      return {}
    })
    routedGatewaySpy.mockImplementation((_c: unknown, _p: unknown, method: string) => requestGateway(method))

    const hook = renderHook(() => {
      const busyRef = useRef(false)
      const creatingSessionRef = useRef(false)
      const cache = useSessionStateCache({
        activeSessionId: null,
        selectedStoredSessionId: null,
        busyRef,
        setMessages,
        setBusy,
        setAwaitingResponse
      })
      const actions = useSessionActions({
        ...cache,
        activeSessionId: null,
        selectedStoredSessionId: null,
        busyRef,
        creatingSessionRef,
        getRouteToken: () => `session:${STORED_A}`,
        getRoutedStoredSessionId: () => STORED_A,
        navigate: vi.fn(),
        requestGateway: requestGateway as never,
        routedSessionId: STORED_A
      })

      return { actions, cache }
    })

    // Seed an empty warm cache from when the chat was born empty.
    act(() => {
      hook.result.current.cache.updateSessionState(
        RUNTIME_A,
        state => ({ ...state, messages: [], owner: OWNER_A, storedSessionId: STORED_A }),
        STORED_A
      )
    })

    await act(async () => {
      await hook.result.current.actions.resumeSession(STORED_A, false, OWNER_A)
    })

    // Empty warm cache was NOT trusted with stale parked message_count=0 -> hydrated the first reply!
    expect(getSession).toHaveBeenCalledTimes(1)
    expect($messages.get()).toHaveLength(2)
  })

  it('MAJOR #7: concurrent turn finishing between early GET and session.activate discards early page and issues a fresh non-coalesced post-activation GET', async () => {
    const parked = makeSessionInfo({
      connection_id: 'vps',
      hidden: true,
      id: STORED_A,
      message_count: 2,
      profile: 'neo',
      title: 'Bot Chat'
    })
    setUnlistedSessionOwnerRows([parked])

    const activateGate = deferred<SessionResumeResult>()
    const earlyMessagesGate = deferred<{ messages: SessionMessage[]; session_id: string }>()
    const freshMessagesGate = deferred<{ messages: SessionMessage[]; session_id: string }>()

    let getMessagesCallCount = 0
    vi.mocked(getLatestSessionMessages).mockImplementation((_id, _scope, opts) => {
      getMessagesCallCount += 1

      if (opts?.fresh) {
        return freshMessagesGate.promise as never
      }

      return earlyMessagesGate.promise as never
    })

    const requestGateway = vi.fn(async (method: string) => {
      if (method === 'session.activate') {
        return activateGate.promise
      }

      return {}
    })
    routedGatewaySpy.mockImplementation((_c: unknown, _p: unknown, method: string) => requestGateway(method))

    const hook = renderHook(() => {
      const busyRef = useRef(false)
      const creatingSessionRef = useRef(false)
      const cache = useSessionStateCache({
        activeSessionId: null,
        selectedStoredSessionId: null,
        busyRef,
        setMessages,
        setBusy,
        setAwaitingResponse
      })
      const actions = useSessionActions({
        ...cache,
        activeSessionId: null,
        selectedStoredSessionId: null,
        busyRef,
        creatingSessionRef,
        getRouteToken: () => `session:${STORED_A}`,
        getRoutedStoredSessionId: () => STORED_A,
        navigate: vi.fn(),
        requestGateway: requestGateway as never,
        routedSessionId: STORED_A
      })

      return { actions, cache }
    })

    const provenance = createPersistedDisplayTranscriptProvenance({
      lineageRootId: null,
      scope: { connectionId: 'vps', profile: 'neo' },
      storedSessionId: STORED_A
    })

    act(() => {
      hook.result.current.cache.updateSessionState(
        RUNTIME_A,
        state => ({
          ...state,
          messages: toChatMessages(HISTORY_A),
          owner: OWNER_A,
          storedSessionId: STORED_A,
          transcriptProvenance: provenance
        }),
        STORED_A
      )
    })

    let resumePromise!: Promise<void>
    await act(async () => {
      resumePromise = hook.result.current.actions.resumeSession(STORED_A, false, OWNER_A)
      await Promise.resolve()
      await Promise.resolve()
    })

    expect(getMessagesCallCount).toBe(1)

    // Early GET returns stale 2-message snapshot, while session.activate reports message_count: 4 (concurrent turn completed!).
    await act(async () => {
      earlyMessagesGate.resolve({ messages: HISTORY_A, session_id: STORED_A })
      activateGate.resolve({
        message_count: 4,
        messages: [],
        messages_omitted: true,
        resumed: STORED_A,
        running: false,
        session_id: RUNTIME_A,
        session_key: STORED_A
      })
      await Promise.resolve()
      await Promise.resolve()
      freshMessagesGate.resolve({ messages: HISTORY_A_WITH_NEW_TURN, session_id: STORED_A })
      await resumePromise
    })

    // Issued a 2nd post-activation GET with `{ fresh: true }` (bypasses in-flight dedupe) and rendered all 4 messages!
    expect(getLatestSessionMessages).toHaveBeenCalledTimes(2)
    expect(getLatestSessionMessages).toHaveBeenNthCalledWith(2, STORED_A, expect.anything(), { fresh: true })
    expect($messages.get()).toHaveLength(4)
  })

  it('parallelizes session.activate + getLatestSessionMessages on idle warm switches and records click -> paint -> runtime -> first_token', async () => {
    const parked = makeSessionInfo({
      connection_id: 'vps',
      hidden: true,
      id: STORED_A,
      message_count: 2,
      profile: 'neo',
      title: 'Bot Chat'
    })

    setUnlistedSessionOwnerRows([parked])

    const activateGate = deferred<SessionResumeResult>()
    const messagesGate = deferred<{ messages: SessionMessage[]; session_id: string }>()
    const submittedPrompts: Array<{ method: string; params: unknown }> = []

    vi.mocked(getLatestSessionMessages).mockImplementation(() => messagesGate.promise as never)

    const requestGateway = vi.fn(async (method: string, params?: Record<string, unknown>) => {
      if (method === 'session.activate') {
        return activateGate.promise
      }

      if (method === 'prompt.submit') {
        submittedPrompts.push({ method, params })

        return { session_id: RUNTIME_A, status: 'started', submission_id: params?.submission_id }
      }

      return {}
    })

    routedGatewaySpy.mockImplementation(
      (_connId: unknown, _profile: unknown, method: string, params?: Record<string, unknown>) =>
        requestGateway(method, params)
    )

    const hook = renderHook(() => {
      const busyRef = useRef(false)
      const creatingSessionRef = useRef(false)
      const queryClient = useRef(new QueryClient()).current

      const cache = useSessionStateCache({
        activeSessionId: null,
        selectedStoredSessionId: null,
        busyRef,
        setMessages,
        setBusy,
        setAwaitingResponse
      })

      const actions = useSessionActions({
        ...cache,
        activeSessionId: null,
        selectedStoredSessionId: null,
        busyRef,
        creatingSessionRef,
        getRouteToken: () => `session:${STORED_A}`,
        getRoutedStoredSessionId: () => STORED_A,
        navigate: vi.fn(),
        requestGateway: requestGateway as never,
        routedSessionId: STORED_A
      })

      const stream = useMessageStream({
        ...cache,
        queryClient,
        hydrateFromStoredSession: noop,
        refreshHermesConfig: noop,
        refreshSessions: noop
      })

      const submitText = useSubmitPrompt({
        activeSessionIdRef: cache.activeSessionIdRef,
        busyRef,
        copy: {
          promptFailed: 'Prompt failed',
          providerCredentialRequired: 'Creds required',
          readOnlyTranscriptSendBlocked: 'Read only'
        } as never,
        createBackendSessionForSend: vi.fn() as never,
        getRoutedStoredSessionId: () => STORED_A,
        getRuntimeIdForStoredSession: id => cache.runtimeIdByStoredSessionIdRef.current.get(id) ?? null,
        getRouteToken: () => `session:${STORED_A}`,
        requestGateway: requestGateway as never,
        resumeStoredSession: vi.fn(),
        runtimeIdByStoredSessionIdRef: cache.runtimeIdByStoredSessionIdRef,
        selectedStoredSessionIdRef: cache.selectedStoredSessionIdRef,
        syncAttachmentsForSubmit: vi.fn(async (sid, atts) => ({ attachments: atts, sessionId: sid })),
        updateSessionState: cache.updateSessionState
      })

      return { actions, cache, stream, submitText }
    })

    const provenance = createPersistedDisplayTranscriptProvenance({
      lineageRootId: null,
      scope: { connectionId: 'vps', profile: 'neo' },
      storedSessionId: STORED_A
    })

    act(() => {
      hook.result.current.cache.updateSessionState(
        RUNTIME_A,
        state => ({
          ...state,
          messages: toChatMessages(HISTORY_A),
          owner: OWNER_A,
          storedSessionId: STORED_A,
          transcriptProvenance: provenance
        }),
        STORED_A
      )
    })

    const switchCid = 'bot-open-warm-1'
    startPerfTrace(switchCid, 'bot-switch', { botKey: 'vps::neo', sessionId: STORED_A })

    let resumePromise!: Promise<void>
    await act(async () => {
      resumePromise = hook.result.current.actions.resumeSession(STORED_A, false, OWNER_A)
      await Promise.resolve()
      await Promise.resolve()
      await Promise.resolve()
    })

    // 1. Populated warm transcript painted immediately, ZERO GET /api/sessions/{id}.
    expect(getSession).not.toHaveBeenCalled()
    expect($messages.get()).toHaveLength(2)

    // 2. BOTH session.activate AND getLatestSessionMessages are in flight IN PARALLEL!
    expect(requestGateway).toHaveBeenCalledWith(
      'session.activate',
      expect.objectContaining({ omit_messages: true, session_id: RUNTIME_A })
    )
    expect(getLatestSessionMessages).toHaveBeenCalledTimes(1)

    await act(async () => {
      activateGate.resolve({
        message_count: 2,
        messages: [],
        messages_omitted: true,
        resumed: STORED_A,
        running: false,
        session_id: RUNTIME_A,
        session_key: STORED_A
      })
      messagesGate.resolve({ messages: HISTORY_A, session_id: STORED_A })
      await resumePromise
    })

    expect(getLatestSessionMessages).toHaveBeenCalledTimes(1)

    await act(async () => {
      const ok = await hook.result.current.submitText('Ping Neo')
      expect(ok).toBe(true)
    })

    expect(submittedPrompts).toHaveLength(1)

    act(() => {
      hook.result.current.stream.handleGatewayEvent({
        payload: { text: 'Pong!' },
        session_id: RUNTIME_A,
        type: 'message.delta'
      })
    })

    const trace = getPerfTrace(switchCid)
    expect(trace).toBeDefined()
    expect(trace?.marks.click).toBeTypeOf('number')
    expect(trace?.marks.paint).toBeTypeOf('number')
    expect(trace?.marks.runtime).toBeTypeOf('number')
    expect(trace?.marks.first_token).toBeTypeOf('number')
  })

  it('BLOCKER #1 + MAJOR #12: pins effective destination BEFORE confirmation hold (A selected / B routed / B failed -> refuses to send to B) and starts send timing BEFORE hold while discarding on failure', async () => {
    const submittedSessions: string[] = []
    const requestGateway = vi.fn(async (method: string, params?: Record<string, unknown>) => {
      if (method === 'prompt.submit') {
        submittedSessions.push(String(params?.session_id))

        return { session_id: params?.session_id, status: 'started', submission_id: params?.submission_id }
      }

      return {}
    })

    setSessionOwnerHint('session-A', OWNER_A)
    setSessionOwnerHint('session-B', OWNER_A)

    const hook = renderHook(() => {
      const busyRef = useRef(false)
      const cache = useSessionStateCache({
        activeSessionId: 'rt-A',
        selectedStoredSessionId: 'session-A',
        busyRef,
        setMessages,
        setBusy,
        setAwaitingResponse
      })

      const submitText = useSubmitPrompt({
        activeSessionIdRef: cache.activeSessionIdRef,
        busyRef,
        copy: {
          promptFailed: 'Prompt failed',
          providerCredentialRequired: 'Creds required',
          readOnlyTranscriptSendBlocked: 'Read only'
        } as never,
        createBackendSessionForSend: vi.fn() as never,
        // A is selected, B is routed!
        getRoutedStoredSessionId: () => 'session-B',
        getRuntimeIdForStoredSession: id => cache.runtimeIdByStoredSessionIdRef.current.get(id) ?? null,
        getRouteToken: () => 'session:session-B',
        requestGateway: requestGateway as never,
        resumeStoredSession: vi.fn(),
        runtimeIdByStoredSessionIdRef: cache.runtimeIdByStoredSessionIdRef,
        selectedStoredSessionIdRef: cache.selectedStoredSessionIdRef,
        syncAttachmentsForSubmit: vi.fn(async (sid, atts) => ({ attachments: atts, sessionId: sid })),
        updateSessionState: cache.updateSessionState
      })

      return { cache, submitText }
    })

    act(() => {
      hook.result.current.cache.updateSessionState('rt-A', s => ({ ...s, storedSessionId: 'session-A' }), 'session-A')
      hook.result.current.cache.updateSessionState('rt-B', s => ({ ...s, storedSessionId: 'session-B' }), 'session-B')
      hook.result.current.cache.activeSessionIdRef.current = 'rt-A'
      hook.result.current.cache.selectedStoredSessionIdRef.current = 'session-A'
    })

    // B has a pending confirmation hold (A has NO hold).
    const holdB = deferred<SessionOpenConfirmationVerdict>()
    holdSubmitsUntilConfirmed('session-B', holdB.promise, HOLD_SCOPE_A)

    let sendPromise!: Promise<boolean>
    await act(async () => {
      sendPromise = hook.result.current.submitText('Never leak to failed B')
      await Promise.resolve()
    })

    // Send timing MUST already have started BEFORE the confirmation hold settles!
    const pendingSendTraces = getPerfTraces().filter(t => t.kind === 'prompt-send')
    expect(pendingSendTraces).toHaveLength(1)
    expect(pendingSendTraces[0].marks.click).toBeTypeOf('number')
    expect(submittedSessions).toEqual([])

    // Now B's hold FAILS -> refuses fail-closed, NEVER sends to B, and discards the failed trace!
    await act(async () => {
      holdB.resolve({ reason: 'B confirmation failed', status: 'failed' })
      await expect(sendPromise).resolves.toBe(false)
    })

    expect(submittedSessions).toEqual([])
    expect(getPerfTraces().filter(t => t.kind === 'prompt-send')).toHaveLength(0)
  })

  it('BLOCKER #2: confirmed redirect discards old runtime & route completely for BOTH queued sends (never hits rt-old) AND real typed dispatchSubmit with text + attachment (transfers composerScope, retains submission_id)', async () => {
    const submittedCalls: Array<{ params: Record<string, unknown> }> = []
    const syncAttachmentCalls: Array<{ sessionId: string; storedSessionId: null | string }> = []
    const resumeCalls: string[] = []

    const requestGateway = vi.fn(async (method: string, params?: Record<string, unknown>) => {
      if (method === 'session.resume') {
        resumeCalls.push(String(params?.session_id))

        return { session_id: params?.session_id === 'bot-a-tip-2' ? 'rt-new' : 'rt-unexpected' }
      }

      if (method === 'prompt.submit') {
        submittedCalls.push({ params: params ?? {} })

        return { session_id: params?.session_id, status: 'started', submission_id: params?.submission_id }
      }

      return {}
    })

    routedGatewaySpy.mockImplementation(
      (_c: unknown, _p: unknown, method: string, params?: Record<string, unknown>) => requestGateway(method, params)
    )

    // Hidden Bot Chat: absent from `$sessions`!
    setSessions([])
    setSessionOwnerHint(STORED_A, OWNER_A)
    setSessionOwnerHint('bot-a-tip-2', OWNER_A)

    const hook = renderHook(() => {
      const busyRef = useRef(false)
      const cache = useSessionStateCache({
        activeSessionId: 'rt-old',
        selectedStoredSessionId: STORED_A,
        busyRef,
        setMessages,
        setBusy,
        setAwaitingResponse
      })

      const submitText = useSubmitPrompt({
        activeSessionIdRef: cache.activeSessionIdRef,
        busyRef,
        copy: {
          promptFailed: 'Prompt failed',
          providerCredentialRequired: 'Creds required',
          readOnlyTranscriptSendBlocked: 'Read only'
        } as never,
        createBackendSessionForSend: vi.fn() as never,
        getRoutedStoredSessionId: () => STORED_A,
        getRuntimeIdForStoredSession: id => cache.runtimeIdByStoredSessionIdRef.current.get(id) ?? null,
        getRouteToken: () => `session:${STORED_A}`,
        requestGateway: requestGateway as never,
        resumeStoredSession: vi.fn(async () => undefined),
        runtimeIdByStoredSessionIdRef: cache.runtimeIdByStoredSessionIdRef,
        selectedStoredSessionIdRef: cache.selectedStoredSessionIdRef,
        syncAttachmentsForSubmit: vi.fn(async (sid, atts, opts) => {
          syncAttachmentCalls.push({ sessionId: sid, storedSessionId: opts?.storedSessionId ?? null })

          return {
            attachments: atts.map((a: ComposerAttachment) => ({ ...a, attachedSessionId: sid, path: `/ws/${a.label}` })),
            sessionId: sid
          }
        }),
        updateSessionState: cache.updateSessionState
      })

      const composer = useComposerSubmit({
        activeQueueSessionKey: STORED_A,
        activeQueueSessionKeyRef: { current: STORED_A },
        attachments: [],
        backendTransition: null,
        busy: false,
        busyInputMode: 'interrupt',
        clearDraft: vi.fn(),
        disabled: false,
        draftRef: { current: '' },
        draftScopeRef: { current: STORED_A },
        drainNextQueued: vi.fn(async () => false),
        editorRef: { current: null },
        exitQueuedEdit: vi.fn(),
        focusInput: vi.fn(),
        inputDisabled: false,
        loadIntoComposer: vi.fn(),
        onCancel: vi.fn(),
        onSteer: undefined,
        onSteerHidden: undefined,
        onSubmit: submitText,
        queueCurrentDraft: vi.fn(async () => false),
        queueEdit: null,
        queuedPrompts: [],
        sessionId: 'rt-old',
        setComposerText: vi.fn(),
        stashAt: vi.fn()
      })

      return { busyRef, cache, composer, submitText }
    })

    act(() => {
      hook.result.current.cache.updateSessionState('rt-old', s => ({ ...s, storedSessionId: STORED_A }), STORED_A)
      hook.result.current.cache.activeSessionIdRef.current = 'rt-old'
      hook.result.current.cache.selectedStoredSessionIdRef.current = STORED_A
    })

    // Subcase A: Queued send targeting `STORED_A` + `rt-old` with original `submission_id: 'sub-queued-1'`.
    // `bot-a-tip-2` has NO runtime mapped yet, so it MUST discard `rt-old` and resume `bot-a-tip-2` -> `rt-new`!
    const gateA = deferred<SessionOpenConfirmationVerdict>()
    holdSubmitsUntilConfirmed(STORED_A, gateA.promise, HOLD_SCOPE_A)

    let queuedPromise!: Promise<boolean>
    await act(async () => {
      queuedPromise = hook.result.current.submitText('Queued prompt after rotation', {
        fromQueue: true,
        sessionId: 'rt-old',
        storedSessionId: STORED_A,
        submission_id: 'sub-queued-1'
      })
      await Promise.resolve()
    })

    await act(async () => {
      gateA.resolve({ sessionId: 'bot-a-tip-2', status: 'redirected' })
      await expect(queuedPromise).resolves.toBe(true)
    })

    expect(resumeCalls).toEqual(['bot-a-tip-2'])
    expect(submittedCalls).toHaveLength(1)
    expect(submittedCalls[0].params.session_id).toBe('rt-new')
    expect(submittedCalls[0].params.session_id).not.toBe('rt-old')
    expect(submittedCalls[0].params.submission_id).toBe('sub-queued-1')

    // Subcase B: Real typed `dispatchSubmit` with text + attachment on hidden Bot Chat (absent from `$sessions`)!
    // Must transfer `composerScope` from `STORED_A` -> `bot-a-tip-2` (NO `composer:old->new` rejection!).
    submittedCalls.length = 0
    syncAttachmentCalls.length = 0
    clearSessionOpenConfirmation()

    act(() => {
      // Simulate Subcase A's turn having finished so the chat is idle for Subcase B's typed send.
      hook.result.current.busyRef.current = false
      setBusy(false)
      hook.result.current.cache.updateSessionState(
        'rt-new',
        s => ({ ...s, awaitingResponse: false, busy: false, storedSessionId: 'bot-a-tip-2' }),
        'bot-a-tip-2'
      )
    })

    const gateB = deferred<SessionOpenConfirmationVerdict>()
    holdSubmitsUntilConfirmed(STORED_A, gateB.promise, HOLD_SCOPE_A)

    const fakeAttachment: ComposerAttachment = {
      id: 'att-1',
      kind: 'image',
      label: 'photo.png',
      mime: 'image/png',
      occurrenceId: 'occ-1',
      path: '/tmp/photo.png',
      refText: '@file:/tmp/photo.png'
    }

    const rejectedSpy = vi.fn()
    act(() => {
      hook.result.current.composer.dispatchSubmit(
        'Typed prompt with image',
        [fakeAttachment],
        undefined,
        { submission_id: 'sub-typed-2' },
        rejectedSpy
      )
    })

    await act(async () => {
      await Promise.resolve()
      gateB.resolve({ sessionId: 'bot-a-tip-2', status: 'redirected' })
      // Flush microtasks for async submit + attachment upload.
      for (let i = 0; i < 8; i += 1) {
        await Promise.resolve()
      }
    })

    expect(rejectedSpy).not.toHaveBeenCalled()
    expect(syncAttachmentCalls).toEqual([{ sessionId: 'rt-new', storedSessionId: 'bot-a-tip-2' }])
    expect(submittedCalls).toHaveLength(1)
    expect(submittedCalls[0].params.session_id).toBe('rt-new')
    expect(submittedCalls[0].params.submission_id).toBe('sub-typed-2')
  })

  it('BLOCKER #3: busy Enter (session.steer / session.redirect / hidden steer) enforces confirmation hold, fails closed on failure or redirect, and preserves user input', async () => {
    const steerCalls: Array<{ method: string; params: unknown }> = []
    const requestGateway = vi.fn(async (method: string, params?: Record<string, unknown>) => {
      if (method === 'session.steer' || method === 'session.redirect') {
        steerCalls.push({ method, params })

        return { status: 'queued' }
      }

      return {}
    })
    routedGatewaySpy.mockImplementation(
      (_c: unknown, _p: unknown, method: string, params?: Record<string, unknown>) => requestGateway(method, params)
    )

    setSessionOwnerHint(STORED_A, OWNER_A)

    const loadIntoComposer = vi.fn()
    const stashAt = vi.fn()
    const draftRef = { current: 'wait, do X instead' }

    const hook = renderHook(() => {
      const busyRef = useRef(true)
      const cache = useSessionStateCache({
        activeSessionId: RUNTIME_A,
        selectedStoredSessionId: STORED_A,
        busyRef,
        setMessages,
        setBusy,
        setAwaitingResponse
      })

      const actions = usePromptActions({
        activeSessionId: RUNTIME_A,
        activeSessionIdRef: cache.activeSessionIdRef,
        branchCurrentSession: vi.fn(async () => false),
        busyRef,
        createBackendSessionForSend: vi.fn() as never,
        getRoutedStoredSessionId: () => STORED_A,
        getRuntimeIdForStoredSession: id => cache.runtimeIdByStoredSessionIdRef.current.get(id) ?? null,
        getRouteToken: () => `session:${STORED_A}`,
        handleSkinCommand: () => '',
        openMemoryGraph: vi.fn(),
        openPickedSession: vi.fn(),
        refreshSessions: vi.fn(async () => undefined),
        requestGateway: requestGateway as never,
        resumeStoredSession: vi.fn(),
        runtimeIdByStoredSessionIdRef: cache.runtimeIdByStoredSessionIdRef,
        selectedStoredSessionIdRef: cache.selectedStoredSessionIdRef,
        startFreshSessionDraft: vi.fn(),
        sttEnabled: false,
        updateSessionState: cache.updateSessionState
      })

      const composer = useComposerSubmit({
        activeQueueSessionKey: STORED_A,
        activeQueueSessionKeyRef: { current: STORED_A },
        attachments: [],
        backendTransition: null,
        busy: true,
        busyInputMode: 'interrupt',
        clearDraft: vi.fn(),
        disabled: false,
        draftRef,
        draftScopeRef: { current: STORED_A },
        drainNextQueued: vi.fn(async () => false),
        editorRef: { current: null },
        exitQueuedEdit: vi.fn(),
        focusInput: vi.fn(),
        inputDisabled: false,
        loadIntoComposer,
        onCancel: vi.fn(),
        onSteer: actions.redirectPrompt,
        onSteerHidden: actions.injectHiddenPrompt,
        onSubmit: actions.submitText,
        queueCurrentDraft: vi.fn(async () => false),
        queueEdit: null,
        queuedPrompts: [],
        sessionId: RUNTIME_A,
        setComposerText: vi.fn(),
        stashAt
      })

      return { actions, cache, composer }
    })

    act(() => {
      hook.result.current.cache.updateSessionState(
        RUNTIME_A,
        s => ({ ...s, busy: true, storedSessionId: STORED_A, turnLive: true }),
        STORED_A
      )
      hook.result.current.cache.activeSessionIdRef.current = RUNTIME_A
      hook.result.current.cache.selectedStoredSessionIdRef.current = STORED_A
    })

    // Case 1: Busy Enter while confirmation is pending -> settles FAILED -> ZERO steer/redirect RPCs, input restored to composer, NOT enqueued!
    const failGate = deferred<SessionOpenConfirmationVerdict>()
    holdSubmitsUntilConfirmed(STORED_A, failGate.promise, HOLD_SCOPE_A)

    act(() => {
      hook.result.current.composer.steerDraft('interrupt')
    })
    await Promise.resolve()
    expect(steerCalls).toEqual([])

    await act(async () => {
      failGate.resolve({ reason: 'confirmation failed', status: 'failed' })
      for (let i = 0; i < 6; i += 1) {
        await Promise.resolve()
      }
    })

    expect(steerCalls).toEqual([])
    expect(getQueuedPrompts(STORED_A)).toHaveLength(0)
    expect(stashAt).toHaveBeenCalledWith(STORED_A, 'wait, do X instead', [])
    expect(loadIntoComposer).toHaveBeenCalledWith('wait, do X instead', [])

    // Direct hidden steer while latched failed -> blocked fail-closed with ZERO session.steer RPCs!
    await expect(hook.result.current.actions.injectHiddenPrompt('hidden note')).resolves.toBe(false)
    expect(steerCalls).toEqual([])

    // Case 2: Busy Enter (`steer`) while confirmation REDIRECTS oldTip -> newTip -> fails closed, ZERO steer to oldTip, input preserved under newTip!
    clearSessionOpenConfirmation()
    loadIntoComposer.mockClear()
    stashAt.mockClear()
    draftRef.current = 'steer after rotation'

    const redirectGate = deferred<SessionOpenConfirmationVerdict>()
    holdSubmitsUntilConfirmed(STORED_A, redirectGate.promise, HOLD_SCOPE_A)

    act(() => {
      hook.result.current.composer.steerDraft('steer')
    })

    await act(async () => {
      redirectGate.resolve({ sessionId: 'bot-a-tip-2', status: 'redirected' })
      for (let i = 0; i < 6; i += 1) {
        await Promise.resolve()
      }
    })

    expect(steerCalls).toEqual([])
    expect(getQueuedPrompts(STORED_A)).toHaveLength(0)
    expect(stashAt).toHaveBeenCalledWith('bot-a-tip-2', 'steer after rotation', [])
    expect(loadIntoComposer).toHaveBeenCalledWith('steer after rotation', [])

    // Direct redirectPrompt & injectHiddenPrompt on redirected hold also fail closed!
    await expect(hook.result.current.actions.redirectPrompt('direct redirect', 'interrupt')).resolves.toBe(false)
    await expect(hook.result.current.actions.injectHiddenPrompt('direct hidden steer')).resolves.toBe(false)
    expect(steerCalls).toEqual([])
  })

  it('BLOCKER #1a: redirect validates ORIGINAL composerScope BEFORE overwriting it so chat A draft/attachment can NEVER reach chat B redirected tip', async () => {
    const submittedCalls: Array<{ params: Record<string, unknown> }> = []
    const syncAttachmentCalls: Array<{ sessionId: string; storedSessionId: null | string }> = []
    const scopeMovedSpy = vi.fn()

    const requestGateway = vi.fn(async (method: string, params?: Record<string, unknown>) => {
      if (method === 'session.resume') {
        return { session_id: 'rt-B-new' }
      }

      if (method === 'prompt.submit') {
        submittedCalls.push({ params: params ?? {} })

        return { session_id: params?.session_id, status: 'started', submission_id: params?.submission_id }
      }

      return {}
    })

    routedGatewaySpy.mockImplementation(
      (_c: unknown, _p: unknown, method: string, params?: Record<string, unknown>) => requestGateway(method, params)
    )

    setSessionOwnerHint('chat-A', OWNER_A)
    setSessionOwnerHint('chat-B', OWNER_A)

    const hook = renderHook(() => {
      const busyRef = useRef(false)
      const cache = useSessionStateCache({
        activeSessionId: 'rt-A',
        selectedStoredSessionId: 'chat-A',
        busyRef,
        setMessages,
        setBusy,
        setAwaitingResponse
      })

      const submitText = useSubmitPrompt({
        activeSessionIdRef: cache.activeSessionIdRef,
        busyRef,
        copy: {
          promptFailed: 'Prompt failed',
          providerCredentialRequired: 'Creds required',
          readOnlyTranscriptSendBlocked: 'Read only'
        } as never,
        createBackendSessionForSend: vi.fn() as never,
        // Chat A is selected/composerScope='chat-A', while chat B is routed!
        getRoutedStoredSessionId: () => 'chat-B',
        getRuntimeIdForStoredSession: id => cache.runtimeIdByStoredSessionIdRef.current.get(id) ?? null,
        getRouteToken: () => 'session:chat-B',
        requestGateway: requestGateway as never,
        resumeStoredSession: vi.fn(async () => undefined),
        runtimeIdByStoredSessionIdRef: cache.runtimeIdByStoredSessionIdRef,
        selectedStoredSessionIdRef: cache.selectedStoredSessionIdRef,
        syncAttachmentsForSubmit: vi.fn(async (sid, atts, opts) => {
          syncAttachmentCalls.push({ sessionId: sid, storedSessionId: opts?.storedSessionId ?? null })

          return { attachments: atts, sessionId: sid }
        }),
        updateSessionState: cache.updateSessionState
      })

      return { cache, submitText }
    })

    act(() => {
      hook.result.current.cache.updateSessionState('rt-A', s => ({ ...s, storedSessionId: 'chat-A' }), 'chat-A')
      hook.result.current.cache.updateSessionState('rt-B', s => ({ ...s, storedSessionId: 'chat-B' }), 'chat-B')
      hook.result.current.cache.activeSessionIdRef.current = 'rt-A'
      hook.result.current.cache.selectedStoredSessionIdRef.current = 'chat-A'
    })

    const holdB = deferred<SessionOpenConfirmationVerdict>()
    holdSubmitsUntilConfirmed('chat-B', holdB.promise, HOLD_SCOPE_A)

    const chatAAttachment: ComposerAttachment = {
      id: 'att-a-1',
      kind: 'file',
      label: 'secret-a.txt',
      path: '/tmp/secret-a.txt',
      refText: '@file:/tmp/secret-a.txt'
    }

    let sendPromise!: Promise<boolean>
    await act(async () => {
      sendPromise = hook.result.current.submitText('Chat A private draft', {
        attachments: [chatAAttachment],
        composerScope: 'chat-A',
        onComposerScopeMoved: scopeMovedSpy
      })
      await Promise.resolve()
    })

    await act(async () => {
      holdB.resolve({ sessionId: 'chat-B-tip-2', status: 'redirected' })
      await expect(sendPromise).resolves.toBe(false)
    })

    // Chat A's draft & attachment MUST NEVER reach chat B's redirected tip!
    expect(scopeMovedSpy).not.toHaveBeenCalled()
    expect(syncAttachmentCalls).toEqual([])
    expect(submittedCalls).toEqual([])
  })

  it('BLOCKER #1b: redirect confirmed by gateway B keeps gateway B owner and NEVER sends prompt.submit to gateway C sharing bare newTip ID', async () => {
    const OWNER_GW_B = { connectionId: 'gw-B', mode: 'remote' as const, profile: 'neo', targetProfile: 'neo' }
    const OWNER_GW_C = { connectionId: 'gw-C', mode: 'remote' as const, profile: 'neo', targetProfile: 'neo' }
    const HOLD_SCOPE_B = { connectionId: 'gw-B', targetProfile: 'neo' }

    const routedCalls: Array<{ connId: unknown; method: string; params: Record<string, unknown> }> = []
    routedGatewaySpy.mockImplementation(
      async (connId: unknown, _profile: unknown, method: string, params?: Record<string, unknown>) => {
        routedCalls.push({ connId, method, params: params ?? {} })

        if (method === 'session.resume') {
          return { session_id: `rt-${String(connId)}-new` }
        }

        if (method === 'prompt.submit') {
          return { session_id: params?.session_id, status: 'started', submission_id: params?.submission_id }
        }

        return {}
      }
    )

    // Gateway B owns `old-tip-b`. Gateway C happens to have a listed session AND owner hint for bare `shared-new-tip`!
    setSessions([
      makeSessionInfo({
        connection_id: 'gw-C',
        id: 'shared-new-tip',
        profile: 'neo',
        title: 'Gateway C colliding chat'
      })
    ])
    setSessionOwnerHint('old-tip-b', OWNER_GW_B)
    setSessionOwnerHint('shared-new-tip', OWNER_GW_C)

    const hook = renderHook(() => {
      const busyRef = useRef(false)
      const cache = useSessionStateCache({
        activeSessionId: 'rt-B-old',
        selectedStoredSessionId: 'old-tip-b',
        busyRef,
        setMessages,
        setBusy,
        setAwaitingResponse
      })

      const submitText = useSubmitPrompt({
        activeSessionIdRef: cache.activeSessionIdRef,
        busyRef,
        copy: {
          promptFailed: 'Prompt failed',
          providerCredentialRequired: 'Creds required',
          readOnlyTranscriptSendBlocked: 'Read only'
        } as never,
        createBackendSessionForSend: vi.fn() as never,
        getRoutedStoredSessionId: () => 'old-tip-b',
        getRuntimeIdForStoredSession: id => cache.runtimeIdByStoredSessionIdRef.current.get(id) ?? null,
        getRouteToken: () => 'session:old-tip-b',
        requestGateway: vi.fn() as never,
        resumeStoredSession: vi.fn(async () => undefined),
        runtimeIdByStoredSessionIdRef: cache.runtimeIdByStoredSessionIdRef,
        selectedStoredSessionIdRef: cache.selectedStoredSessionIdRef,
        syncAttachmentsForSubmit: vi.fn(async (sid, atts) => ({ attachments: atts, sessionId: sid })),
        updateSessionState: cache.updateSessionState
      })

      return { cache, submitText }
    })

    act(() => {
      hook.result.current.cache.updateSessionState('rt-B-old', s => ({ ...s, storedSessionId: 'old-tip-b' }), 'old-tip-b')
      // Even if gateway C already has a runtime cached under bare `shared-new-tip`, redirect on B MUST NOT reuse it!
      hook.result.current.cache.updateSessionState(
        'rt-C-colliding',
        s => ({ ...s, storedSessionId: 'shared-new-tip' }),
        'shared-new-tip'
      )
      hook.result.current.cache.activeSessionIdRef.current = 'rt-B-old'
      hook.result.current.cache.selectedStoredSessionIdRef.current = 'old-tip-b'
    })

    const holdB = deferred<SessionOpenConfirmationVerdict>()
    holdSubmitsUntilConfirmed('old-tip-b', holdB.promise, HOLD_SCOPE_B)

    let sendPromise!: Promise<boolean>
    await act(async () => {
      sendPromise = hook.result.current.submitText('Stay on gateway B')
      await Promise.resolve()
    })

    await act(async () => {
      holdB.resolve({ sessionId: 'shared-new-tip', status: 'redirected' })
      await expect(sendPromise).resolves.toBe(true)
    })

    const resumeTargets = routedCalls.filter(c => c.method === 'session.resume')
    const submitTargets = routedCalls.filter(c => c.method === 'prompt.submit')

    expect(resumeTargets).toHaveLength(1)
    expect(resumeTargets[0].connId).toBe('gw-B')
    expect(submitTargets).toHaveLength(1)
    expect(submitTargets[0].connId).toBe('gw-B')
    expect(submitTargets[0].params.session_id).toBe('rt-gw-B-new')
    expect(routedCalls.some(c => c.connId === 'gw-C')).toBe(false)
  })

  it('BLOCKER #2a: failed hold latched during session-busy retry stops the retry fail-closed instead of issuing a second prompt.submit', async () => {
    vi.useFakeTimers()

    try {
      let submitAttempts = 0
      const requestGateway = vi.fn(async (method: string) => {
        if (method === 'prompt.submit') {
          submitAttempts += 1

          if (submitAttempts === 1) {
            // While busy retry sleeps, a failed confirmation hold latches on STORED_A!
            const failedGate = deferred<SessionOpenConfirmationVerdict>()
            holdSubmitsUntilConfirmed(STORED_A, failedGate.promise, HOLD_SCOPE_A)
            failedGate.resolve({ reason: 'confirmation failed mid-retry', status: 'failed' })

            throw new Error('session busy')
          }

          return { session_id: RUNTIME_A, status: 'started' }
        }

        return {}
      })

      routedGatewaySpy.mockImplementation(
        (_c: unknown, _p: unknown, method: string) => requestGateway(method)
      )

      setSessionOwnerHint(STORED_A, OWNER_A)

      const hook = renderHook(() => {
        const busyRef = useRef(false)
        const cache = useSessionStateCache({
          activeSessionId: RUNTIME_A,
          selectedStoredSessionId: STORED_A,
          busyRef,
          setMessages,
          setBusy,
          setAwaitingResponse
        })

        const submitText = useSubmitPrompt({
          activeSessionIdRef: cache.activeSessionIdRef,
          busyRef,
          copy: {
            promptFailed: 'Prompt failed',
            providerCredentialRequired: 'Creds required',
            readOnlyTranscriptSendBlocked: 'Read only'
          } as never,
          createBackendSessionForSend: vi.fn() as never,
          getRoutedStoredSessionId: () => STORED_A,
          getRuntimeIdForStoredSession: id => cache.runtimeIdByStoredSessionIdRef.current.get(id) ?? null,
          getRouteToken: () => `session:${STORED_A}`,
          requestGateway: requestGateway as never,
          resumeStoredSession: vi.fn(),
          runtimeIdByStoredSessionIdRef: cache.runtimeIdByStoredSessionIdRef,
          selectedStoredSessionIdRef: cache.selectedStoredSessionIdRef,
          syncAttachmentsForSubmit: vi.fn(async (sid, atts) => ({ attachments: atts, sessionId: sid })),
          updateSessionState: cache.updateSessionState
        })

        return { cache, submitText }
      })

      act(() => {
        hook.result.current.cache.updateSessionState(RUNTIME_A, s => ({ ...s, storedSessionId: STORED_A }), STORED_A)
        hook.result.current.cache.activeSessionIdRef.current = RUNTIME_A
        hook.result.current.cache.selectedStoredSessionIdRef.current = STORED_A
      })

      let sendPromise!: Promise<boolean>
      await act(async () => {
        sendPromise = hook.result.current.submitText('Stop retry on latched failure')
        await Promise.resolve()
      })

      await act(async () => {
        await vi.advanceTimersByTimeAsync(500)
        await expect(sendPromise).resolves.toBe(false)
      })

      // Attempt 1 returned session busy, then failed hold latched -> retry callback refused fail-closed (ZERO 2nd submit!).
      expect(submitAttempts).toBe(1)
    } finally {
      vi.useRealTimers()
    }
  })

  it('BLOCKER #2b: pre-Enter file-drop uploads wait for pending confirmation hold, refuse on failed hold, and upload only after confirmed', async () => {
    const readFileSpy = vi.fn(async () => 'data:text/plain;base64,aGVsbG8=')
    const origDesktop = window.hermesDesktop
    window.hermesDesktop = {
      ...(origDesktop ?? {}),
      readFileDataUrlForAttach: readFileSpy
    } as typeof window.hermesDesktop

    try {
      const uploadCalls: Array<{ method: string; params: Record<string, unknown> }> = []
      const requestGateway = vi.fn(async (method: string, params?: Record<string, unknown>) => {
        if (method === 'file.attach' || method === 'file.attach_bytes') {
          uploadCalls.push({ method, params: params ?? {} })

          return { attached: true, ref_text: '@file:/ws/report.txt' }
        }

        return {}
      })

      routedGatewaySpy.mockImplementation(
        (_c: unknown, _p: unknown, method: string, params?: Record<string, unknown>) => requestGateway(method, params)
      )

      setSessionOwnerHint(STORED_A, OWNER_A)

      const hook = renderHook(() => {
        const busyRef = useRef(false)
        const cache = useSessionStateCache({
          activeSessionId: RUNTIME_A,
          selectedStoredSessionId: STORED_A,
          busyRef,
          setMessages,
          setBusy,
          setAwaitingResponse
        })

        const actions = usePromptActions({
          activeSessionId: RUNTIME_A,
          activeSessionIdRef: cache.activeSessionIdRef,
          branchCurrentSession: vi.fn(async () => false),
          busyRef,
          createBackendSessionForSend: vi.fn() as never,
          getRoutedStoredSessionId: () => STORED_A,
          getRuntimeIdForStoredSession: id => cache.runtimeIdByStoredSessionIdRef.current.get(id) ?? null,
          getRouteToken: () => `session:${STORED_A}`,
          handleSkinCommand: () => '',
          openMemoryGraph: vi.fn(),
          openPickedSession: vi.fn(),
          refreshSessions: vi.fn(async () => undefined),
          requestGateway: requestGateway as never,
          resumeStoredSession: vi.fn(),
          runtimeIdByStoredSessionIdRef: cache.runtimeIdByStoredSessionIdRef,
          selectedStoredSessionIdRef: cache.selectedStoredSessionIdRef,
          startFreshSessionDraft: vi.fn(),
          sttEnabled: false,
          updateSessionState: cache.updateSessionState
        })

        return { actions, cache }
      })

      act(() => {
        hook.result.current.cache.updateSessionState(RUNTIME_A, s => ({ ...s, storedSessionId: STORED_A }), STORED_A)
        hook.result.current.cache.activeSessionIdRef.current = RUNTIME_A
        hook.result.current.cache.selectedStoredSessionIdRef.current = STORED_A
      })

      // Case 1: Pending hold -> drop file -> ZERO reads/uploads while pending -> settles FAILED -> STILL ZERO uploads!
      const failGate = deferred<SessionOpenConfirmationVerdict>()
      holdSubmitsUntilConfirmed(STORED_A, failGate.promise, HOLD_SCOPE_A)

      await act(async () => {
        $composerAttachments.set([
          {
            id: 'drop-fail-1',
            kind: 'file',
            label: 'secret.txt',
            path: '/tmp/secret.txt',
            refText: '@file:/tmp/secret.txt'
          }
        ])
        await Promise.resolve()
        await Promise.resolve()
      })

      expect(readFileSpy).not.toHaveBeenCalled()
      expect(uploadCalls).toEqual([])

      await act(async () => {
        failGate.resolve({ reason: 'unconfirmed', status: 'failed' })
        for (let i = 0; i < 6; i += 1) {
          await Promise.resolve()
        }
      })

      expect(readFileSpy).not.toHaveBeenCalled()
      expect(uploadCalls).toEqual([])

      // Case 1b: Dropping ANOTHER file while the failed hold is ALREADY latched -> ZERO reads/uploads!
      await act(async () => {
        $composerAttachments.set([
          {
            id: 'drop-fail-2',
            kind: 'file',
            label: 'secret-2.txt',
            path: '/tmp/secret-2.txt',
            refText: '@file:/tmp/secret-2.txt'
          }
        ])
        await Promise.resolve()
        await Promise.resolve()
      })

      expect(readFileSpy).not.toHaveBeenCalled()
      expect(uploadCalls).toEqual([])

      // Case 2: Pending hold -> drop file -> waits -> settles CONFIRMED -> uploads cleanly AFTER confirmation!
      clearSessionOpenConfirmation()
      act(() => {
        clearComposerAttachments()
      })
      const confirmGate = deferred<SessionOpenConfirmationVerdict>()
      holdSubmitsUntilConfirmed(STORED_A, confirmGate.promise, HOLD_SCOPE_A)

      await act(async () => {
        $composerAttachments.set([
          {
            id: 'drop-ok-1',
            kind: 'file',
            label: 'report.txt',
            path: '/tmp/report.txt',
            refText: '@file:/tmp/report.txt'
          }
        ])
        await Promise.resolve()
        await Promise.resolve()
      })

      expect(readFileSpy).not.toHaveBeenCalled()
      expect(uploadCalls).toEqual([])

      await act(async () => {
        confirmGate.resolve({ sessionId: STORED_A, status: 'confirmed' })
        for (let i = 0; i < 10; i += 1) {
          await Promise.resolve()
        }
      })

      expect(uploadCalls).toHaveLength(1)
      expect(uploadCalls[0].method).toBe('file.attach')
      expect($composerAttachments.get().find(a => a.id === 'drop-ok-1')?.attachedSessionId).toBe(RUNTIME_A)
    } finally {
      window.hermesDesktop = origDesktop
    }
  })

  it('BLOCKER #6: rewind (4-row pre-activation page + 2-row activation response) discards early page and runs fresh { fresh: true } GET', async () => {
    const parked = makeSessionInfo({
      connection_id: 'vps',
      hidden: true,
      id: STORED_A,
      message_count: 4,
      profile: 'neo',
      title: 'Bot Chat'
    })
    setUnlistedSessionOwnerRows([parked])

    const activateGate = deferred<SessionResumeResult>()
    const earlyMessagesGate = deferred<{ messages: SessionMessage[]; session_id: string }>()
    const freshMessagesGate = deferred<{ messages: SessionMessage[]; session_id: string }>()

    vi.mocked(getLatestSessionMessages).mockImplementation((_id, _scope, opts) => {
      if (opts?.fresh) {
        return freshMessagesGate.promise as never
      }

      return earlyMessagesGate.promise as never
    })

    const requestGateway = vi.fn(async (method: string) => {
      if (method === 'session.activate') {
        return activateGate.promise
      }

      return {}
    })
    routedGatewaySpy.mockImplementation((_c: unknown, _p: unknown, method: string) => requestGateway(method))

    const hook = renderHook(() => {
      const busyRef = useRef(false)
      const creatingSessionRef = useRef(false)
      const cache = useSessionStateCache({
        activeSessionId: null,
        selectedStoredSessionId: null,
        busyRef,
        setMessages,
        setBusy,
        setAwaitingResponse
      })
      const actions = useSessionActions({
        ...cache,
        activeSessionId: null,
        selectedStoredSessionId: null,
        busyRef,
        creatingSessionRef,
        getRouteToken: () => `session:${STORED_A}`,
        getRoutedStoredSessionId: () => STORED_A,
        navigate: vi.fn(),
        requestGateway: requestGateway as never,
        routedSessionId: STORED_A
      })

      return { actions, cache }
    })

    const provenance = createPersistedDisplayTranscriptProvenance({
      lineageRootId: null,
      scope: { connectionId: 'vps', profile: 'neo' },
      storedSessionId: STORED_A
    })

    act(() => {
      hook.result.current.cache.updateSessionState(
        RUNTIME_A,
        state => ({
          ...state,
          messages: toChatMessages(HISTORY_A_WITH_NEW_TURN),
          owner: OWNER_A,
          storedSessionId: STORED_A,
          transcriptProvenance: provenance
        }),
        STORED_A
      )
    })

    let resumePromise!: Promise<void>
    await act(async () => {
      resumePromise = hook.result.current.actions.resumeSession(STORED_A, false, OWNER_A)
      await Promise.resolve()
      await Promise.resolve()
    })

    // Early pre-activation GET returns 4 rows, while session.activate reports message_count: 2 (rewound!).
    await act(async () => {
      earlyMessagesGate.resolve({ messages: HISTORY_A_WITH_NEW_TURN, session_id: STORED_A })
      activateGate.resolve({
        message_count: 2,
        messages: [],
        messages_omitted: true,
        resumed: STORED_A,
        running: false,
        session_id: RUNTIME_A,
        session_key: STORED_A
      })
      await Promise.resolve()
      await Promise.resolve()
      freshMessagesGate.resolve({ messages: HISTORY_A, session_id: STORED_A })
      await resumePromise
    })

    // MUST discard the stale 4-row early page and issue a fresh `{ fresh: true }` post-activation GET!
    expect(getLatestSessionMessages).toHaveBeenCalledTimes(2)
    expect(getLatestSessionMessages).toHaveBeenNthCalledWith(2, STORED_A, expect.anything(), { fresh: true })
    expect($messages.get()).toHaveLength(2)
  })
})
