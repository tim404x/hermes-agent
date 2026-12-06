import type { GatewayEvent } from '@hermes/shared'
import { QueryClient } from '@tanstack/react-query'
import { act, cleanup, render } from '@testing-library/react'
import { type MutableRefObject, useEffect, useRef } from 'react'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import type { ClientSessionState } from '@/app/types'
import type { ChatMessage } from '@/lib/chat-messages'
import { createClientSessionState } from '@/lib/chat-runtime'
import {
  readInFlightTurnJournal,
  recoverInFlightTurnJournal,
  resetInFlightTurnJournalStateForTests
} from '@/lib/inflight-turn-journal'

import { useSessionStateCache } from '../use-session-state-cache'

import { type MessageStreamHarness, renderMessageStream } from './test-harness'

import { useMessageStream } from './index'

const SID = 'session-1'
let stream: MessageStreamHarness
let states: Map<string, ClientSessionState>
type UpdateSessionState = (
  sessionId: string,
  updater: (state: ClientSessionState) => ClientSessionState,
  storedSessionId?: string | null
) => ClientSessionState
let updateSessionState: ReturnType<typeof vi.fn<UpdateSessionState>>

/** The shared harness, but writing through a spy so the unmount test can count
 *  the writes that happen after teardown. */
function mountStream() {
  stream = renderMessageStream(SID, { states, updateSessionState })
}

const assistantText = () => stream.text()

describe('useMessageStream delta flush scheduling', () => {
  beforeEach(() => {
    vi.useFakeTimers()
    states = new Map()
    updateSessionState = vi.fn((sessionId: string, updater: (state: ClientSessionState) => ClientSessionState) => {
      const next = updater(states.get(sessionId) ?? createClientSessionState())
      states.set(sessionId, next)

      return next
    })
    vi.spyOn(performance, 'now').mockReturnValue(100)
    vi.spyOn(window, 'requestAnimationFrame').mockImplementation(() => 1)
    vi.spyOn(window, 'cancelAnimationFrame').mockImplementation(() => undefined)
    vi.spyOn(document, 'hasFocus').mockReturnValue(false)
  })

  afterEach(() => {
    cleanup()
    vi.useRealTimers()
    vi.restoreAllMocks()
  })

  it('flushes streaming text on a bounded timer while the window is unfocused', async () => {
    mountStream()

    act(() => stream.appendDelta(SID, 'still streaming'))

    expect(window.requestAnimationFrame).not.toHaveBeenCalled()
    expect(assistantText()).toBe('')

    await act(async () => {
      await vi.advanceTimersByTimeAsync(0)
    })

    expect(assistantText()).toBe('still streaming')
  })

  it('flushes queued text immediately when a hidden window becomes visible', () => {
    vi.mocked(performance.now).mockReturnValue(0)
    mountStream()

    act(() => stream.appendDelta(SID, 'caught up on focus'))
    expect(assistantText()).toBe('')
    expect(vi.getTimerCount()).toBe(1)

    Object.defineProperty(globalThis.document, 'visibilityState', {
      configurable: true,
      value: 'visible'
    })

    act(() => globalThis.document.dispatchEvent(new Event('visibilitychange')))

    expect(assistantText()).toBe('caught up on focus')
    expect(vi.getTimerCount()).toBe(0)
  })

  it('flushes queued text on focus when visibility remains visible', () => {
    vi.mocked(performance.now).mockReturnValue(0)
    Object.defineProperty(globalThis.document, 'visibilityState', {
      configurable: true,
      value: 'visible'
    })
    mountStream()

    act(() => stream.appendDelta(SID, 'focused without visibility change'))
    expect(assistantText()).toBe('')
    expect(vi.getTimerCount()).toBe(1)

    act(() => globalThis.window.dispatchEvent(new Event('focus')))

    expect(assistantText()).toBe('focused without visibility change')
  })

  it('cancels the pending timer on unmount and flushes exactly once', async () => {
    vi.mocked(performance.now).mockReturnValue(0)
    mountStream()

    act(() => stream.appendDelta(SID, 'final delta'))
    expect(vi.getTimerCount()).toBe(1)

    cleanup()

    expect(vi.getTimerCount()).toBe(0)
    expect(assistantText()).toBe('final delta')
    const updatesAfterUnmount = updateSessionState.mock.calls.length

    await vi.advanceTimersByTimeAsync(100)

    expect(updateSessionState).toHaveBeenCalledTimes(updatesAfterUnmount)
    expect(window.requestAnimationFrame).not.toHaveBeenCalled()
  })
})

describe('useMessageStream composed with the real useSessionStateCache', () => {
  // The tests above mock updateSessionState, so they validate the adaptive
  // arithmetic but not the production ordering contract: runFlush's
  // measurement rAF must be registered AFTER the view-sync rAF that the real
  // updateSessionState schedules inside syncSessionStateToView, so the
  // measured frame cost includes the deferred $messages commit it adapts to.
  let cache: ReturnType<typeof useSessionStateCache> | null = null
  let published: ChatMessage[]
  let appendAssistantDelta: ((sessionId: string, delta: string) => void) | null = null
  let handleGatewayEvent: ((event: GatewayEvent) => void) | null = null

  function ComposedHarness() {
    const busyRef: MutableRefObject<boolean> = { current: false }
    const queryClientRef = useRef(new QueryClient())

    const sessionCache = useSessionStateCache({
      activeSessionId: SID,
      busyRef,
      selectedStoredSessionId: null,
      setAwaitingResponse: () => undefined,
      setBusy: () => undefined,
      setMessages: messages => {
        published = messages
      }
    })

    const stream = useMessageStream({
      activeSessionIdRef: sessionCache.activeSessionIdRef,
      hydrateFromStoredSession: vi.fn(async () => undefined),
      queryClient: queryClientRef.current,
      refreshHermesConfig: vi.fn(async () => undefined),
      refreshSessions: vi.fn(async () => undefined),
      sessionStateByRuntimeIdRef: sessionCache.sessionStateByRuntimeIdRef,
      updateSessionState: sessionCache.updateSessionState
    })

    useEffect(() => {
      appendAssistantDelta = stream.appendAssistantDelta
      handleGatewayEvent = stream.handleGatewayEvent
      cache = sessionCache
    }, [stream.appendAssistantDelta, stream.handleGatewayEvent, sessionCache])

    return null
  }

  function cachedText() {
    const message = cache?.sessionStateByRuntimeIdRef.current.get(SID)?.messages.at(-1)
    const part = message?.parts.at(-1)

    return part?.type === 'text' ? part.text : ''
  }

  function publishedText() {
    const part = published.at(-1)?.parts.at(-1)

    return part?.type === 'text' ? part.text : ''
  }

  beforeEach(() => {
    vi.useFakeTimers()
    resetInFlightTurnJournalStateForTests()
    window.localStorage.clear()
    appendAssistantDelta = null
    handleGatewayEvent = null
    cache = null
    published = []
    vi.spyOn(performance, 'now').mockReturnValue(100)
    vi.spyOn(window, 'requestAnimationFrame').mockImplementation(() => 1)
    vi.spyOn(window, 'cancelAnimationFrame').mockImplementation(() => undefined)
    vi.spyOn(document, 'hasFocus').mockReturnValue(false)
  })

  afterEach(() => {
    cleanup()
    resetInFlightTurnJournalStateForTests()
    vi.useRealTimers()
    vi.restoreAllMocks()
  })

  it('measures the frame cost through the real view-sync rAF and adapts the next gap', async () => {
    let now = 1000
    vi.mocked(performance.now).mockImplementation(() => now)
    const rafCallbacks: FrameRequestCallback[] = []
    vi.mocked(window.requestAnimationFrame).mockImplementation(cb => {
      rafCallbacks.push(cb)

      return rafCallbacks.length
    })

    render(<ComposedHarness />)
    expect(appendAssistantDelta).not.toBeNull()

    // Mid-turn state: busy keeps the view sync on the deferred rAF path
    // (terminal/needing-input states flush synchronously instead).
    act(() => {
      cache!.updateSessionState(SID, state => ({ ...state, busy: true }))
    })
    expect(rafCallbacks).toHaveLength(1)
    // Drain the seed's own view-sync rAF so the flush below starts clean.
    act(() => rafCallbacks.shift()!(now))

    act(() => appendAssistantDelta!(SID, 'first'))
    await act(async () => {
      await vi.advanceTimersByTimeAsync(0)
    })

    // The store write landed synchronously, but the $messages publish is
    // deferred: exactly two rAF callbacks are pending — first the cache's
    // view-sync, then runFlush's measurement.
    expect(cachedText()).toBe('first')
    expect(publishedText()).toBe('')
    expect(rafCallbacks).toHaveLength(2)

    // Draining the FIRST registered callback must be what publishes the
    // deferred commit; that identity is the ordering contract. It runs until
    // 60ms into the frame (React commit + Streamdown re-parse).
    now = 1100
    act(() => rafCallbacks[0](1040))
    expect(publishedText()).toBe('first')

    // The measurement callback closes the same frame: 60ms of in-frame work,
    // so the next adaptive floor is 3x = 180ms.
    act(() => rafCallbacks[1](1040))

    act(() => appendAssistantDelta!(SID, 'second'))
    await act(async () => {
      await vi.advanceTimersByTimeAsync(79)
    })

    expect(cachedText()).toBe('first')

    await act(async () => {
      await vi.advanceTimersByTimeAsync(1)
    })

    expect(cachedText()).toBe('firstsecond')
  })

  it('keeps the write-cost fallback when the parked renderer never fires rAF', async () => {
    let now = 1000
    vi.mocked(performance.now).mockImplementation(() => now)
    // Parked renderer: rAF callbacks are accepted but never run.
    vi.mocked(window.requestAnimationFrame).mockImplementation(() => 1)

    render(<ComposedHarness />)

    act(() => {
      cache!.updateSessionState(SID, state => ({ ...state, busy: true }))
    })

    act(() => appendAssistantDelta!(SID, 'first'))
    await act(async () => {
      await vi.advanceTimersByTimeAsync(0)
    })

    expect(cachedText()).toBe('first')

    // 100ms later (well past the 33ms floor): the next flush is immediate.
    now = 1100
    act(() => appendAssistantDelta!(SID, 'second'))
    await act(async () => {
      await vi.advanceTimersByTimeAsync(0)
    })

    expect(cachedText()).toBe('firstsecond')
  })

  it('recovers delivered deltas with parked timers and frames, including after switching sessions', () => {
    let now = 0
    vi.mocked(performance.now).mockImplementation(() => now)
    const prompt: ChatMessage = { id: 'u1', role: 'user', parts: [{ type: 'text', text: 'continue' }] }
    const storedId = 'parked-recovery'
    render(<ComposedHarness />)
    act(() => {
      cache!.updateSessionState(SID, state => ({
        ...state,
        storedSessionId: storedId,
        busy: true,
        messages: [prompt]
      }))
      appendAssistantDelta!(SID, 'first')
    })

    now = 41
    act(() => appendAssistantDelta!(SID, ' second'))
    expect(cachedText()).toBe('first second')
    expect(readInFlightTurnJournal(storedId)).toBeNull()

    // Neither timer nor rAF callbacks run. Data delivery must carry progress
    // through both production buffers, not just journal an empty cached tail.
    now = 401
    act(() => appendAssistantDelta!(SID, ' third'))
    now = 402
    act(() => appendAssistantDelta!(SID, ' fourth'))
    const recovered = recoverInFlightTurnJournal(storedId, [prompt])
    expect(recovered.applied).toBe(true)
    expect(recovered.messages.at(-1)?.parts).toEqual([
      expect.objectContaining({ type: 'text', text: 'first second third fourth' })
    ])
    expect(publishedText()).toBe('')

    // A session switch must not strand the old session's final quiet chunk.
    now = 410
    act(() => appendAssistantDelta!(SID, ' quiet'))
    cache!.activeSessionIdRef.current = 'another-session'
    now = 450
    act(() => appendAssistantDelta!(SID, ' tail'))
    expect(cachedText()).toBe('first second third fourth quiet tail')
    act(() => vi.advanceTimersByTime(400))
    expect(readInFlightTurnJournal(storedId)?.messages.at(-1)?.parts).toEqual([
      expect.objectContaining({ type: 'text', text: 'first second third fourth quiet tail' })
    ])
    expect(publishedText()).toBe('')
  })

  it('commits the very first delta of a live streaming burst immediately on rAF while batching rapid follow-ups', async () => {
    let now = 0
    vi.mocked(performance.now).mockImplementation(() => now)
    vi.mocked(globalThis.document.hasFocus).mockReturnValue(true)
    Object.defineProperty(globalThis.document, 'visibilityState', {
      configurable: true,
      value: 'visible'
    })
    const rafCallbacks: FrameRequestCallback[] = []
    vi.mocked(window.requestAnimationFrame).mockImplementation(cb => {
      rafCallbacks.push(cb)

      return rafCallbacks.length
    })

    render(<ComposedHarness />)

    // Live turn starts (`message.start`). Drain its view-sync rAF so the first token starts clean.
    act(() => {
      handleGatewayEvent!({ payload: {}, session_id: SID, type: 'message.start' })
    })
    while (rafCallbacks.length > 0) {
      act(() => rafCallbacks.shift()!(now))
    }

    // Even at now=0 (inside the 40ms floor), the VERY FIRST delta commits immediately
    // with zero timer advancement and enters the very next single view-sync rAF.
    act(() => {
      handleGatewayEvent!({ payload: { text: 'Hello' }, session_id: SID, type: 'message.delta' })
    })
    expect(cachedText()).toBe('Hello')
    expect(publishedText()).toBe('')
    expect(rafCallbacks).toHaveLength(2)

    // Draining the single view-sync rAF paints the first token immediately.
    act(() => rafCallbacks.shift()!(now))
    expect(publishedText()).toBe('Hello')
    act(() => rafCallbacks.shift()!(now))

    // Subsequent rapid deltas within the 40ms floor remain smoothly batched instead of flushing per token.
    now = 5
    act(() => {
      handleGatewayEvent!({ payload: { text: ' world' }, session_id: SID, type: 'message.delta' })
      handleGatewayEvent!({ payload: { text: '!' }, session_id: SID, type: 'message.delta' })
    })
    expect(cachedText()).toBe('Hello')
    expect(rafCallbacks).toHaveLength(0)

    now = 39
    await act(async () => {
      await vi.advanceTimersByTimeAsync(34)
    })
    expect(cachedText()).toBe('Hello')

    now = 45
    await act(async () => {
      await vi.advanceTimersByTimeAsync(6)
    })
    expect(cachedText()).toBe('Hello world!')
    expect(rafCallbacks).toHaveLength(2)
    act(() => rafCallbacks.shift()!(now))
    expect(publishedText()).toBe('Hello world!')
    act(() => rafCallbacks.shift()!(now))

    // After a quiet pause (>= 40ms) during the same live turn, the next burst's leading delta commits immediately again.
    now = 200
    act(() => {
      handleGatewayEvent!({ payload: { text: ' Next.' }, session_id: SID, type: 'message.delta' })
    })
    expect(cachedText()).toBe('Hello world! Next.')
    expect(rafCallbacks).toHaveLength(2)
    act(() => rafCallbacks.shift()!(now))
    expect(publishedText()).toBe('Hello world! Next.')
    act(() => rafCallbacks.shift()!(now))
  })

  it('commits the very first reasoning.delta of a live turn immediately and batches rapid follow-up reasoning', async () => {
    let now = 0
    vi.mocked(performance.now).mockImplementation(() => now)
    vi.mocked(globalThis.document.hasFocus).mockReturnValue(true)
    Object.defineProperty(globalThis.document, 'visibilityState', {
      configurable: true,
      value: 'visible'
    })
    const rafCallbacks: FrameRequestCallback[] = []
    vi.mocked(window.requestAnimationFrame).mockImplementation(cb => {
      rafCallbacks.push(cb)

      return rafCallbacks.length
    })

    render(<ComposedHarness />)

    act(() => {
      handleGatewayEvent!({ payload: {}, session_id: SID, type: 'message.start' })
    })
    while (rafCallbacks.length > 0) {
      act(() => rafCallbacks.shift()!(now))
    }

    const cachedReasoning = () => {
      const part = cache?.sessionStateByRuntimeIdRef.current
        .get(SID)
        ?.messages.at(-1)
        ?.parts.find(p => p.type === 'reasoning')

      return part?.type === 'reasoning' ? part.text : ''
    }

    act(() => {
      handleGatewayEvent!({ payload: { text: 'Thinking' }, session_id: SID, type: 'reasoning.delta' })
    })
    expect(cachedReasoning()).toBe('Thinking')
    expect(rafCallbacks).toHaveLength(2)
    while (rafCallbacks.length > 0) {
      act(() => rafCallbacks.shift()!(now))
    }

    now = 5
    act(() => {
      handleGatewayEvent!({ payload: { text: ' deeper' }, session_id: SID, type: 'reasoning.delta' })
    })
    expect(cachedReasoning()).toBe('Thinking')
    expect(rafCallbacks).toHaveLength(0)

    now = 45
    await act(async () => {
      await vi.advanceTimersByTimeAsync(40)
    })
    expect(cachedReasoning()).toBe('Thinking deeper')
  })

  it('tracks first-token immediate flush separately for reasoning/thinking vs message.delta', async () => {
    let now = 0
    vi.mocked(performance.now).mockImplementation(() => now)
    vi.mocked(globalThis.document.hasFocus).mockReturnValue(true)
    Object.defineProperty(globalThis.document, 'visibilityState', {
      configurable: true,
      value: 'visible'
    })
    const rafCallbacks: FrameRequestCallback[] = []
    vi.mocked(window.requestAnimationFrame).mockImplementation(cb => {
      rafCallbacks.push(cb)

      return rafCallbacks.length
    })

    render(<ComposedHarness />)

    act(() => {
      handleGatewayEvent!({ payload: {}, session_id: SID, type: 'message.start' })
    })
    while (rafCallbacks.length > 0) {
      act(() => rafCallbacks.shift()!(now))
    }

    const cachedReasoning = () => {
      const part = cache?.sessionStateByRuntimeIdRef.current
        .get(SID)
        ?.messages.at(-1)
        ?.parts.find(p => p.type === 'reasoning')

      return part?.type === 'reasoning' ? part.text : ''
    }

    // Preceding thinking.delta + reasoning.delta create the bubble and stamp streamId.
    act(() => {
      handleGatewayEvent!({ payload: { text: 'Waiting on model...' }, session_id: SID, type: 'thinking.delta' })
      handleGatewayEvent!({ payload: { text: 'Plan:' }, session_id: SID, type: 'reasoning.delta' })
    })
    expect(cachedReasoning()).toBe('Plan:')
    expect(cache?.sessionStateByRuntimeIdRef.current.get(SID)?.streamId).toBeTruthy()
    while (rafCallbacks.length > 0) {
      act(() => rafCallbacks.shift()!(now))
    }

    // Rapid follow-up reasoning delta coalesces under the 40ms floor.
    now = 5
    act(() => {
      handleGatewayEvent!({ payload: { text: ' step 1' }, session_id: SID, type: 'reasoning.delta' })
    })
    expect(cachedReasoning()).toBe('Plan:')

    // Still well inside the 40ms floor (now=10), the VERY FIRST visible message.delta MUST
    // commit immediately instead of being delayed by reasoning.delta having set streamId!
    now = 10
    act(() => {
      handleGatewayEvent!({ payload: { text: 'Visible answer' }, session_id: SID, type: 'message.delta' })
    })
    expect(cachedText()).toBe('Visible answer')
    expect(cachedReasoning()).toBe('Plan: step 1')
    expect(rafCallbacks).toHaveLength(2)
    act(() => rafCallbacks.shift()!(now))
    expect(publishedText()).toBe('Visible answer')
    act(() => rafCallbacks.shift()!(now))

    // Subsequent rapid message.delta tokens still batch under the adaptive floor.
    now = 15
    act(() => {
      handleGatewayEvent!({ payload: { text: ' continued' }, session_id: SID, type: 'message.delta' })
    })
    expect(cachedText()).toBe('Visible answer')
    expect(rafCallbacks).toHaveLength(0)

    now = 55
    await act(async () => {
      await vi.advanceTimersByTimeAsync(40)
    })
    expect(cachedText()).toBe('Visible answer continued')
  })

  it('flushes only the affected session on immediate first-token arrival without draining another session early', async () => {
    const SID_B = 'session-2'
    let now = 0
    vi.mocked(performance.now).mockImplementation(() => now)
    vi.mocked(globalThis.document.hasFocus).mockReturnValue(true)
    Object.defineProperty(globalThis.document, 'visibilityState', {
      configurable: true,
      value: 'visible'
    })
    const rafCallbacks: FrameRequestCallback[] = []
    vi.mocked(window.requestAnimationFrame).mockImplementation(cb => {
      rafCallbacks.push(cb)

      return rafCallbacks.length
    })

    render(<ComposedHarness />)

    const cachedTextFor = (sessionId: string) => {
      const part = cache?.sessionStateByRuntimeIdRef.current
        .get(sessionId)
        ?.messages.at(-1)
        ?.parts.findLast(p => p.type === 'text')

      return part?.type === 'text' ? part.text : ''
    }

    // Session A starts and commits token #1 immediately, then queues token #2 on the 40ms floor.
    act(() => {
      handleGatewayEvent!({ payload: {}, session_id: SID, type: 'message.start' })
      handleGatewayEvent!({ payload: { text: 'A1' }, session_id: SID, type: 'message.delta' })
    })
    expect(cachedTextFor(SID)).toBe('A1')
    while (rafCallbacks.length > 0) {
      act(() => rafCallbacks.shift()!(now))
    }

    now = 5
    act(() => {
      handleGatewayEvent!({ payload: { text: ' A2' }, session_id: SID, type: 'message.delta' })
    })
    expect(cachedTextFor(SID)).toBe('A1')

    // Session B starts and receives token #1 at now=10: Session B flushes immediately,
    // while Session A's queued ' A2' MUST remain queued and its scheduled timer stays alive!
    now = 10
    act(() => {
      handleGatewayEvent!({ payload: {}, session_id: SID_B, type: 'message.start' })
      handleGatewayEvent!({ payload: { text: 'B1' }, session_id: SID_B, type: 'message.delta' })
    })
    expect(cachedTextFor(SID_B)).toBe('B1')
    expect(cachedTextFor(SID)).toBe('A1')

    // Session B's follow-up token #2 at now=15 batches under the floor instead of flushing immediately.
    now = 15
    act(() => {
      handleGatewayEvent!({ payload: { text: ' B2' }, session_id: SID_B, type: 'message.delta' })
    })
    expect(cachedTextFor(SID_B)).toBe('B1')
    expect(cachedTextFor(SID)).toBe('A1')

    // 1ms before Session A's scheduled timer expires (now=39): neither queued delta has flushed yet.
    now = 39
    await act(async () => {
      await vi.advanceTimersByTimeAsync(34)
    })
    expect(cachedTextFor(SID)).toBe('A1')
    expect(cachedTextFor(SID_B)).toBe('B1')

    // When Session A's scheduled timer fires at now=40, both sessions' queued deltas drain cleanly.
    now = 40
    await act(async () => {
      await vi.advanceTimersByTimeAsync(1)
    })
    expect(cachedTextFor(SID)).toBe('A1 A2')
    expect(cachedTextFor(SID_B)).toBe('B1 B2')
  })
})
