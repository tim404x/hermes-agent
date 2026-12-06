// @vitest-environment jsdom
import { afterEach, describe, expect, it } from 'vitest'

import {
  acceptPerfTracePromptSend,
  bindPerfTraceRuntime,
  bindPerfTraceSession,
  bindPerfTraceTurn,
  bindRuntimeToSessionPerfTraces,
  clearPerfTraces,
  createPromptSendCorrelationId,
  discardPerfTrace,
  getPerfTrace,
  getPerfTraces,
  hashOpaqueBotKey,
  markPerfTrace,
  markPerfTraceForSession,
  type PerfTraceGlobalHandle,
  startPerfTrace
} from './perf-trace'

afterEach(() => {
  clearPerfTraces()
})

describe('perf-trace correlation timing instrumentation', () => {
  it('links click -> paint -> runtime -> first_token under a single correlationId with an opaque zero-PII botKey', () => {
    const cid = 'bot-open-1-abc-1'

    startPerfTrace(cid, 'bot-switch', { botKey: 'vps::neo', sessionId: 'sess-neo' }, 100)
    markPerfTraceForSession('sess-neo', 'paint', 112.5)
    bindRuntimeToSessionPerfTraces('sess-neo', 'rt-neo-1')
    markPerfTraceForSession('sess-neo', 'runtime', 188)
    markPerfTraceForSession('rt-neo-1', 'first_token', 410)
    // Subsequent deltas must never overwrite the first_token mark.
    markPerfTraceForSession('rt-neo-1', 'first_token', 520)

    const trace = getPerfTrace(cid)

    expect(trace).toBeDefined()
    expect(trace?.marks).toEqual({
      click: 100,
      first_token: 410,
      paint: 112.5,
      runtime: 188
    })
    expect(trace?.deltasMs).toEqual({
      clickToFirstToken: 310,
      clickToPaint: 12.5,
      clickToRuntime: 88,
      paintToRuntime: 75.5
    })
    // Opaque deterministic hash — raw connection/profile names never appear in traces.
    expect(trace?.botKey).toBe(hashOpaqueBotKey('vps::neo'))
    expect(trace?.botKey).not.toContain('vps')
    expect(trace?.botKey).not.toContain('neo')
    expect(trace?.sessionId).toBe('sess-neo')
    expect(trace?.runtimeId).toBe('rt-neo-1')
  })

  it('stamps first_token on both the active bot-switch trace and an accepted prompt-send trace, and ignores unaccepted / mismatched turns', () => {
    const switchId = 'bot-open-2-def-2'
    const sendId = createPromptSendCorrelationId()

    startPerfTrace(switchId, 'bot-switch', { botKey: 'vps::maya', sessionId: 'sess-maya' }, 10)
    markPerfTraceForSession('sess-maya', 'paint', 20)
    bindRuntimeToSessionPerfTraces('sess-maya', 'rt-maya')
    markPerfTraceForSession('sess-maya', 'runtime', 75)

    // Send starts at Enter BEFORE confirmation/admission (accepted: false).
    startPerfTrace(sendId, 'prompt-send', { runtimeId: 'rt-maya', sessionId: 'sess-maya' }, 300)

    // Stray delta from a prior turn BEFORE acceptance must NOT stamp the prompt-send trace.
    markPerfTraceForSession('rt-maya', 'first_token', 350, { admissionId: 'prev-sub', turnId: 'turn-prev' })
    expect(getPerfTrace(sendId)?.marks.first_token).toBeUndefined()

    // Server accepts our submission.
    acceptPerfTracePromptSend(sendId, { runtimeId: 'rt-maya', sessionId: 'sess-maya', submissionId: 'sub-42' })
    bindPerfTraceTurn('rt-maya', { admissionId: 'sub-42', turnId: 'turn-42' })

    // A delta belonging to a DIFFERENT submission/turn must NOT stamp our trace.
    markPerfTraceForSession('rt-maya', 'first_token', 410, { admissionId: 'sub-other', turnId: 'turn-other' })
    expect(getPerfTrace(sendId)?.marks.first_token).toBeUndefined()

    // Matching delta stamps our accepted trace cleanly!
    markPerfTraceForSession('rt-maya', 'first_token', 550, { admissionId: 'sub-42', turnId: 'turn-42' })

    expect(getPerfTrace(switchId)?.deltasMs.clickToFirstToken).toBe(340)
    expect(getPerfTrace(sendId)?.deltasMs.clickToFirstToken).toBe(250)
  })

  it('retires old runtime & session reverse-index bindings on rebind so a stray delta on rOld never stamps first_token', () => {
    const cid = 'bot-open-rebind-1'

    startPerfTrace(cid, 'bot-switch', { botKey: 'vps::nova', runtimeId: 'rOld', sessionId: 'sess-old' }, 1000)
    markPerfTrace(cid, 'paint', { sessionId: 'sess-old' }, 1015)

    // Rebind onto rNew / sess-new-tip — rOld and sess-old MUST be retired!
    bindPerfTraceSession(cid, 'sess-new-tip', 'rNew')
    bindPerfTraceRuntime(cid, 'rNew')

    // Stray delta on retired rOld must NOT stamp first_token!
    markPerfTraceForSession('rOld', 'first_token', 1050)
    expect(getPerfTrace(cid)?.marks.first_token).toBeUndefined()

    // Real runtime settle & delta on rNew DO stamp!
    markPerfTraceForSession('sess-new-tip', 'runtime', 1090)
    markPerfTraceForSession('rNew', 'first_token', 1400)

    expect(getPerfTrace(cid)).toMatchObject({
      deltasMs: {
        clickToFirstToken: 400,
        clickToPaint: 15,
        clickToRuntime: 90,
        paintToRuntime: 75
      },
      runtimeId: 'rNew',
      sessionId: 'sess-new-tip'
    })
  })

  it('discards cancelled or failed traces completely so no later delta can stamp them', () => {
    const sendId = createPromptSendCorrelationId()
    startPerfTrace(sendId, 'prompt-send', { runtimeId: 'rt-cancel', sessionId: 'sess-cancel' }, 200)
    acceptPerfTracePromptSend(sendId, { runtimeId: 'rt-cancel', sessionId: 'sess-cancel', submissionId: 'sub-cancel' })

    discardPerfTrace(sendId)

    expect(getPerfTrace(sendId)).toBeUndefined()
    expect(getPerfTraces()).toHaveLength(0)

    // Later stray delta on rt-cancel is harmless and creates no ghost record.
    markPerfTraceForSession('rt-cancel', 'first_token', 350, { admissionId: 'sub-cancel' })
    expect(getPerfTrace(sendId)).toBeUndefined()
    expect(getPerfTraces()).toHaveLength(0)
  })

  it('bounds the ring buffer to 100 entries and exposes window.__hermesPerfTrace', () => {
    for (let i = 0; i < 120; i += 1) {
      startPerfTrace(`trace-${i}`, 'prompt-send', { sessionId: `s-${i}` }, i)
    }

    expect(getPerfTraces()).toHaveLength(100)
    expect(getPerfTrace('trace-0')).toBeUndefined()
    expect(getPerfTrace('trace-19')).toBeUndefined()
    expect(getPerfTrace('trace-20')).toBeDefined()
    expect(getPerfTrace('trace-119')).toBeDefined()

    const handle = (window as unknown as { __hermesPerfTrace?: PerfTraceGlobalHandle }).__hermesPerfTrace
    expect(handle).toBeDefined()
    expect(handle?.snapshot()).toHaveLength(100)
    handle?.clear()
    expect(getPerfTraces()).toHaveLength(0)
  })
})
