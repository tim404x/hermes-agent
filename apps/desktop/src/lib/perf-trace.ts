/**
 * Lightweight correlation-ID timing instrumentation for end-to-end click/send
 * latency measurement (`click -> paint -> runtime -> first_token`).
 *
 * Design invariants:
 * - Zero PII / zero message content: only opaque correlation ids, session ids,
 *   opaque hashed bot keys, timestamps, and millisecond deltas.
 * - Bounded in-memory ring buffer (`MAX_PERF_TRACES`) so memory never grows.
 * - Idempotent per stage: the first occurrence of each stage wins (e.g. a 2nd
 *   streamed delta never overwrites `first_token`).
 * - Accurate attribution: rebinding a trace to a new runtime/session retires
 *   the old reverse-index binding so stray deltas on `rOld` can never stamp
 *   `first_token`; cancelled/failed traces are discarded; `prompt-send` traces
 *   only accept `first_token` after server admission and respect submission/turn
 *   identity when reported on events.
 * - Zero hot-path overhead: plain Map/array operations; debug console logging
 *   is opt-in via `window.__hermesPerfTraceDebug = true`.
 */

export type PerfTraceKind = 'bot-switch' | 'prompt-send'
export type PerfTraceStage = 'click' | 'first_token' | 'paint' | 'runtime'

export interface PerfTraceMarks {
  click?: number
  first_token?: number
  paint?: number
  runtime?: number
}

export interface PerfTraceDeltasMs {
  clickToFirstToken?: number
  clickToPaint?: number
  clickToRuntime?: number
  paintToRuntime?: number
}

export interface PerfTraceRecord {
  /** For `prompt-send` traces: false until `prompt.submit` is admitted by the
   *  backend so stray deltas from an earlier turn never stamp an unaccepted send. */
  accepted?: boolean
  /** Opaque non-reversible hash of the bot owner key (zero raw profile/host PII). */
  botKey?: string
  correlationId: string
  deltasMs: PerfTraceDeltasMs
  kind: PerfTraceKind
  marks: PerfTraceMarks
  runtimeId?: string
  sessionId?: string
  startedAtEpochMs: number
  submissionId?: string
  turnId?: string
}

export interface PerfTraceStartMeta {
  botKey?: string
  runtimeId?: string | null
  sessionId?: string | null
  submissionId?: string | null
}

export interface PerfTraceMarkMeta {
  botKey?: string
  kind?: PerfTraceKind
  runtimeId?: string | null
  sessionId?: string | null
}

export interface PerfTraceFirstTokenMatch {
  admissionId?: null | string
  turnId?: null | string
}

export interface PerfTraceGlobalHandle {
  clear: () => void
  getTrace: (correlationId: string) => PerfTraceRecord | undefined
  getTraces: () => readonly PerfTraceRecord[]
  snapshot: () => PerfTraceRecord[]
}

const MAX_PERF_TRACES = 100
const MAX_FIELD_CHARS = 120

const ring: PerfTraceRecord[] = []
const byCorrelationId = new Map<string, PerfTraceRecord>()
// Latest correlation IDs awaiting downstream marks for a given stored session
// or runtime id. Old bindings are retired on rebind or discard.
const activeBySessionKey = new Map<string, string[]>()
// Active accepted prompt-send traces indexed by submission/admission id.
const activeBySubmissionId = new Map<string, string>()

let sendCorrelationSeq = 0

function nowMonotonicMs(): number {
  return typeof performance !== 'undefined' && typeof performance.now === 'function' ? performance.now() : Date.now()
}

function sanitizeId(raw: null | string | undefined): string | undefined {
  if (typeof raw !== 'string') {
    return undefined
  }

  const trimmed = raw.replace(/[\r\n\t]+/g, ' ').trim()

  if (!trimmed) {
    return undefined
  }

  return trimmed.length <= MAX_FIELD_CHARS ? trimmed : trimmed.slice(0, MAX_FIELD_CHARS)
}

/** Deterministic non-reversible opaque digest for bot identifiers so diagnostic
 *  traces can correlate repeat switches without recording raw connection/profile names. */
export function hashOpaqueBotKey(raw: null | string | undefined): string | undefined {
  const clean = sanitizeId(raw)

  if (!clean) {
    return undefined
  }

  let h1 = 0x811c9dc5
  let h2 = 0x9e3779b9

  for (let i = 0; i < clean.length; i += 1) {
    const ch = clean.charCodeAt(i)
    h1 ^= ch
    h1 = Math.imul(h1, 0x01000193) >>> 0
    h2 ^= ch
    h2 = Math.imul(h2, 0x85ebca6b) >>> 0
  }

  return `bot-${h1.toString(16).padStart(8, '0')}${h2.toString(16).padStart(8, '0')}`
}

function roundDelta(start: number | undefined, end: number | undefined): number | undefined {
  if (typeof start !== 'number' || typeof end !== 'number' || !Number.isFinite(start) || !Number.isFinite(end)) {
    return undefined
  }

  return Math.max(0, Math.round((end - start) * 100) / 100)
}

function recomputeDeltas(record: PerfTraceRecord): void {
  const { click, first_token, paint, runtime } = record.marks
  const deltas: PerfTraceDeltasMs = {}

  const clickToPaint = roundDelta(click, paint)

  if (clickToPaint !== undefined) {
    deltas.clickToPaint = clickToPaint
  }

  const clickToRuntime = roundDelta(click, runtime)

  if (clickToRuntime !== undefined) {
    deltas.clickToRuntime = clickToRuntime
  }

  const clickToFirstToken = roundDelta(click, first_token)

  if (clickToFirstToken !== undefined) {
    deltas.clickToFirstToken = clickToFirstToken
  }

  const paintToRuntime = roundDelta(paint, runtime)

  if (paintToRuntime !== undefined) {
    deltas.paintToRuntime = paintToRuntime
  }

  record.deltasMs = deltas
}

function registerSessionKey(key: string | undefined, correlationId: string): void {
  if (!key) {
    return
  }

  const list = activeBySessionKey.get(key)

  if (!list) {
    activeBySessionKey.set(key, [correlationId])

    return
  }

  if (!list.includes(correlationId)) {
    list.push(correlationId)

    // Cap per-key history to avoid stale accumulation if a session never streams.
    if (list.length > 6) {
      list.shift()
    }
  }
}

function unregisterSessionKey(key: string | undefined, correlationId: string): void {
  if (!key) {
    return
  }

  const list = activeBySessionKey.get(key)

  if (!list) {
    return
  }

  const next = list.filter(id => id !== correlationId)

  if (next.length === 0) {
    activeBySessionKey.delete(key)
  } else if (next.length !== list.length) {
    activeBySessionKey.set(key, next)
  }
}

function evictCorrelationFromIndexes(correlationId: string, submissionId?: string): void {
  for (const [key, list] of activeBySessionKey.entries()) {
    const next = list.filter(id => id !== correlationId)

    if (next.length === 0) {
      activeBySessionKey.delete(key)
    } else if (next.length !== list.length) {
      activeBySessionKey.set(key, next)
    }
  }

  if (submissionId && activeBySubmissionId.get(submissionId) === correlationId) {
    activeBySubmissionId.delete(submissionId)
  } else {
    for (const [subId, cid] of activeBySubmissionId.entries()) {
      if (cid === correlationId) {
        activeBySubmissionId.delete(subId)
      }
    }
  }
}

function maybeDebugLog(stage: PerfTraceStage, record: PerfTraceRecord): void {
  if (typeof window === 'undefined') {
    return
  }

  if (!(window as unknown as { __hermesPerfTraceDebug?: boolean }).__hermesPerfTraceDebug) {
    return
  }

  console.debug(
    `[hermes-perf] ${stage} ${JSON.stringify({
      correlationId: record.correlationId,
      deltasMs: record.deltasMs,
      kind: record.kind,
      ...(record.botKey ? { botKey: record.botKey } : {}),
      ...(record.sessionId ? { sessionId: record.sessionId } : {})
    })}`
  )
}

export function createPromptSendCorrelationId(): string {
  sendCorrelationSeq += 1

  return `prompt-send-${Date.now().toString(36)}-${sendCorrelationSeq}`
}

export function startPerfTrace(
  correlationId: string,
  kind: PerfTraceKind,
  meta: PerfTraceStartMeta = {},
  timestampMs = nowMonotonicMs()
): PerfTraceRecord {
  const id = sanitizeId(correlationId) || createPromptSendCorrelationId()
  const existing = byCorrelationId.get(id)

  if (existing) {
    if (meta.sessionId !== undefined) {
      bindPerfTraceSession(id, meta.sessionId, meta.runtimeId)
    } else if (meta.runtimeId !== undefined) {
      bindPerfTraceRuntime(id, meta.runtimeId)
    }

    return existing
  }

  const sessionId = sanitizeId(meta.sessionId)
  const runtimeId = sanitizeId(meta.runtimeId)
  const botKey = hashOpaqueBotKey(meta.botKey)
  const submissionId = sanitizeId(meta.submissionId)

  const record: PerfTraceRecord = {
    ...(kind === 'prompt-send' ? { accepted: false } : {}),
    ...(botKey ? { botKey } : {}),
    correlationId: id,
    deltasMs: {},
    kind,
    marks: { click: timestampMs },
    ...(runtimeId ? { runtimeId } : {}),
    ...(sessionId ? { sessionId } : {}),
    startedAtEpochMs: Date.now(),
    ...(submissionId ? { submissionId } : {})
  }

  if (ring.length >= MAX_PERF_TRACES) {
    const evicted = ring.shift()

    if (evicted) {
      byCorrelationId.delete(evicted.correlationId)
      evictCorrelationFromIndexes(evicted.correlationId, evicted.submissionId)
    }
  }

  ring.push(record)
  byCorrelationId.set(id, record)
  registerSessionKey(sessionId, id)
  registerSessionKey(runtimeId, id)

  if (submissionId) {
    activeBySubmissionId.set(submissionId, id)
  }

  maybeDebugLog('click', record)

  return record
}

/** Discard a cancelled, superseded, or failed trace so no stray downstream
 *  delta or runtime event can ever stamp it. */
export function discardPerfTrace(correlationId: null | string | undefined): void {
  const id = sanitizeId(correlationId)

  if (!id) {
    return
  }

  const record = byCorrelationId.get(id)

  if (!record) {
    return
  }

  byCorrelationId.delete(id)
  evictCorrelationFromIndexes(id, record.submissionId)

  const index = ring.indexOf(record)

  if (index >= 0) {
    ring.splice(index, 1)
  }
}

export function bindPerfTraceSession(
  correlationId: string,
  sessionId: null | string | undefined,
  runtimeId?: null | string
): void {
  const id = sanitizeId(correlationId)

  if (!id) {
    return
  }

  const record = byCorrelationId.get(id)

  if (!record) {
    return
  }

  const cleanSession = sanitizeId(sessionId)

  if (sessionId === null) {
    if (record.sessionId && record.sessionId !== record.runtimeId) {
      unregisterSessionKey(record.sessionId, id)
    }

    delete record.sessionId
  } else if (cleanSession) {
    if (record.sessionId && record.sessionId !== cleanSession && record.sessionId !== record.runtimeId) {
      unregisterSessionKey(record.sessionId, id)
    }

    record.sessionId = cleanSession
    registerSessionKey(cleanSession, id)
  }

  if (runtimeId === null) {
    if (record.runtimeId && record.runtimeId !== record.sessionId) {
      unregisterSessionKey(record.runtimeId, id)
    }

    delete record.runtimeId
  } else {
    const cleanRuntime = sanitizeId(runtimeId)

    if (cleanRuntime) {
      if (record.runtimeId && record.runtimeId !== cleanRuntime && record.runtimeId !== record.sessionId) {
        unregisterSessionKey(record.runtimeId, id)
      }

      record.runtimeId = cleanRuntime
      registerSessionKey(cleanRuntime, id)
    }
  }
}

export function bindPerfTraceRuntime(correlationId: string, runtimeId: null | string | undefined): void {
  const id = sanitizeId(correlationId)

  if (!id) {
    return
  }

  const record = byCorrelationId.get(id)

  if (!record) {
    return
  }

  if (runtimeId === null) {
    if (record.runtimeId && record.runtimeId !== record.sessionId) {
      unregisterSessionKey(record.runtimeId, id)
    }

    delete record.runtimeId

    return
  }

  const cleanRuntime = sanitizeId(runtimeId)

  if (!cleanRuntime) {
    return
  }

  if (record.runtimeId && record.runtimeId !== cleanRuntime && record.runtimeId !== record.sessionId) {
    unregisterSessionKey(record.runtimeId, id)
  }

  record.runtimeId = cleanRuntime
  registerSessionKey(cleanRuntime, id)
}

/** Mark a `prompt-send` trace as accepted by the backend, binding its exact
 *  accepted `(sessionId, runtimeId, submissionId)` and retiring any previous
 *  stale runtime/session bindings so only deltas for this turn can stamp it. */
export function acceptPerfTracePromptSend(
  correlationId: string,
  accepted: {
    runtimeId: string
    sessionId?: null | string
    submissionId?: null | string
  }
): void {
  const id = sanitizeId(correlationId)

  if (!id) {
    return
  }

  const record = byCorrelationId.get(id)

  if (!record) {
    return
  }

  if (accepted.sessionId !== undefined) {
    bindPerfTraceSession(id, accepted.sessionId, accepted.runtimeId)
  } else {
    bindPerfTraceRuntime(id, accepted.runtimeId)
  }

  const cleanSub = sanitizeId(accepted.submissionId)

  if (cleanSub) {
    if (record.submissionId && record.submissionId !== cleanSub && activeBySubmissionId.get(record.submissionId) === id) {
      activeBySubmissionId.delete(record.submissionId)
    }

    record.submissionId = cleanSub
    activeBySubmissionId.set(cleanSub, id)
  }

  record.accepted = true
}

/** Associate a `message.start`'s `turnId` (and optional `admissionId`) with the
 *  matching active trace(s) on `sessionIdOrRuntimeId` so subsequent deltas from
 *  a different turn cannot stamp `first_token`. */
export function bindPerfTraceTurn(
  sessionIdOrRuntimeId: null | string | undefined,
  turn: { admissionId?: null | string; turnId?: null | string }
): void {
  const key = sanitizeId(sessionIdOrRuntimeId)
  const cleanTurn = sanitizeId(turn.turnId)
  const cleanAdmission = sanitizeId(turn.admissionId)

  if (!key || (!cleanTurn && !cleanAdmission)) {
    return
  }

  if (cleanAdmission) {
    const matchedCid = activeBySubmissionId.get(cleanAdmission)
    const matched = matchedCid ? byCorrelationId.get(matchedCid) : undefined

    if (matched && cleanTurn && !matched.turnId) {
      matched.turnId = cleanTurn
    }
  }

  const ids = activeBySessionKey.get(key)

  if (!ids) {
    return
  }

  for (let i = ids.length - 1; i >= 0; i -= 1) {
    const record = byCorrelationId.get(ids[i])

    if (!record || record.marks.first_token !== undefined) {
      continue
    }

    if (record.kind === 'prompt-send') {
      if (record.accepted === false) {
        continue
      }

      if (cleanAdmission && record.submissionId && record.submissionId !== cleanAdmission) {
        continue
      }

      if (cleanTurn && !record.turnId) {
        record.turnId = cleanTurn
      }

      break
    }
  }

  for (let i = ids.length - 1; i >= 0; i -= 1) {
    const record = byCorrelationId.get(ids[i])

    if (!record || record.kind !== 'bot-switch' || record.marks.first_token !== undefined) {
      continue
    }

    if (cleanTurn && !record.turnId) {
      record.turnId = cleanTurn
    }

    break
  }
}

/** Link a runtimeId onto every active trace currently bound to `storedSessionId`,
 *  retiring each trace's previous runtime binding if it changed. */
export function bindRuntimeToSessionPerfTraces(
  storedSessionId: null | string | undefined,
  runtimeId: null | string | undefined
): void {
  const cleanSession = sanitizeId(storedSessionId)
  const cleanRuntime = sanitizeId(runtimeId)

  if (!cleanSession || !cleanRuntime) {
    return
  }

  const ids = activeBySessionKey.get(cleanSession)

  if (!ids) {
    return
  }

  for (const id of [...ids]) {
    bindPerfTraceRuntime(id, cleanRuntime)
  }
}

export function markPerfTrace(
  correlationId: string,
  stage: PerfTraceStage,
  meta: PerfTraceMarkMeta = {},
  timestampMs = nowMonotonicMs()
): PerfTraceRecord | undefined {
  const id = sanitizeId(correlationId)

  if (!id) {
    return undefined
  }

  const record = byCorrelationId.get(id)

  if (!record) {
    if (stage === 'click') {
      return startPerfTrace(id, meta.kind ?? 'bot-switch', meta, timestampMs)
    }

    return undefined
  }

  if (meta.sessionId !== undefined) {
    bindPerfTraceSession(id, meta.sessionId, meta.runtimeId)
  } else if (meta.runtimeId !== undefined) {
    bindPerfTraceRuntime(id, meta.runtimeId)
  }

  if (record.marks[stage] !== undefined) {
    return record
  }

  record.marks[stage] = timestampMs
  recomputeDeltas(record)
  maybeDebugLog(stage, record)

  return record
}

/** Mark a stage (`paint`, `runtime`, or `first_token`) on active traces bound to
 *  a stored session id or runtime id. For `first_token`, stamps both the most
 *  recent eligible `prompt-send` trace (accepted + matching admission/turn when
 *  reported) and the most recent eligible `bot-switch` trace on that runtime. */
export function markPerfTraceForSession(
  sessionIdOrRuntimeId: null | string | undefined,
  stage: Exclude<PerfTraceStage, 'click'>,
  timestampMs = nowMonotonicMs(),
  match?: PerfTraceFirstTokenMatch
): void {
  const key = sanitizeId(sessionIdOrRuntimeId)

  if (!key) {
    return
  }

  const cleanAdmission = sanitizeId(match?.admissionId)
  const cleanTurn = sanitizeId(match?.turnId)

  // If the stream event carries an explicit admission_id matching an active
  // prompt-send trace, stamp that exact trace first.
  const stampedKinds = new Set<PerfTraceKind>()

  if (stage === 'first_token' && cleanAdmission) {
    const exactId = activeBySubmissionId.get(cleanAdmission)
    const exact = exactId ? byCorrelationId.get(exactId) : undefined

    if (
      exact &&
      exact.kind === 'prompt-send' &&
      exact.accepted !== false &&
      (!exact.runtimeId || exact.runtimeId === key || exact.sessionId === key) &&
      (!cleanTurn || !exact.turnId || exact.turnId === cleanTurn)
    ) {
      if (exact.marks.first_token === undefined) {
        exact.marks.first_token = timestampMs
        recomputeDeltas(exact)
        maybeDebugLog(stage, exact)
      }

      stampedKinds.add('prompt-send')
    }
  }

  const ids = activeBySessionKey.get(key)

  if (!ids || ids.length === 0) {
    return
  }

  for (let i = ids.length - 1; i >= 0; i -= 1) {
    const id = ids[i]
    const record = byCorrelationId.get(id)

    if (!record) {
      continue
    }

    if (stage === 'paint' || stage === 'runtime') {
      // Only bot-switch traces track paint/runtime stages; stop at the latest
      // bot-switch trace for this session so earlier switches are not backfilled.
      if (record.kind !== 'bot-switch') {
        continue
      }

      if (record.marks[stage] === undefined) {
        record.marks[stage] = timestampMs
        recomputeDeltas(record)
        maybeDebugLog(stage, record)
      }

      break
    }

    if (stampedKinds.has(record.kind)) {
      continue
    }

    // Never stamp an unaccepted prompt-send trace (still awaiting confirmation
    // hold or pre-receipt), nor one bound to a different runtime/submission/turn.
    if (record.kind === 'prompt-send') {
      if (record.accepted === false) {
        continue
      }

      if (record.runtimeId && record.runtimeId !== key) {
        continue
      }

      if (cleanAdmission && record.submissionId && record.submissionId !== cleanAdmission) {
        continue
      }

      if (cleanTurn && record.turnId && record.turnId !== cleanTurn) {
        continue
      }
    } else {
      if (record.runtimeId && record.runtimeId !== key) {
        continue
      }

      if (cleanTurn && record.turnId && record.turnId !== cleanTurn) {
        continue
      }
    }

    if (record.marks.first_token === undefined) {
      record.marks.first_token = timestampMs
      recomputeDeltas(record)
      maybeDebugLog(stage, record)
    }

    stampedKinds.add(record.kind)

    if (stampedKinds.size >= 2) {
      break
    }
  }
}

export function getPerfTraces(): readonly PerfTraceRecord[] {
  return ring
}

export function getPerfTrace(correlationId: string): PerfTraceRecord | undefined {
  return byCorrelationId.get(correlationId)
}

export function clearPerfTraces(): void {
  ring.length = 0
  byCorrelationId.clear()
  activeBySessionKey.clear()
  activeBySubmissionId.clear()
}

function snapshotPerfTraces(): PerfTraceRecord[] {
  return ring.map(record => ({
    ...record,
    deltasMs: { ...record.deltasMs },
    marks: { ...record.marks }
  }))
}

if (typeof window !== 'undefined') {
  const handle: PerfTraceGlobalHandle = {
    clear: clearPerfTraces,
    getTrace: getPerfTrace,
    getTraces: getPerfTraces,
    snapshot: snapshotPerfTraces
  }

  ;(window as unknown as { __hermesPerfTrace?: PerfTraceGlobalHandle }).__hermesPerfTrace = handle
}
