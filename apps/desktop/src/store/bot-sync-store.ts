import { prefetchLatestSessionTail } from '@/api/sessions'
import {
  type ChatMessage,
  stripPendingClarifyProjectionForCache,
  toChatMessages,
  withUniqueToolCallIdsWithinMessage
} from '@/lib/chat-messages'
import {
  $botRosterCanonicalRows,
  type BotRosterCanonicalEntry,
  botRosterCanonicalFingerprint
} from '@/store/bot-roster-canonical'
import { $clarifyRequests } from '@/store/clarify'
import { normalizeProfileKey } from '@/store/profile'
import { $activeSessionId } from '@/store/session'
import type { SessionOwnerRoute } from '@/store/session-request-router'
import { $sessionStates, $sessionTiles, runtimeSessionOwner } from '@/store/session-states'
import {
  dropTranscriptTail,
  getTranscriptTailWriteVersion,
  saveTranscriptTail,
  type TranscriptTailScope
} from '@/store/transcript-tail-cache'

export type BotSyncMessagesPage = NonNullable<Awaited<ReturnType<typeof prefetchLatestSessionTail>>>

/**
 * Local-first 6-bot canonical tail sync store (Wave 4B).
 *
 * Keeps the latest canonical conversation tails (up to 60 messages + owner/lineage
 * tip watermark) hot in renderer RAM for all roster bots (up to 8 bots, covering
 * all 6 Hub bots). Hydrates once in the background at Desktop boot with bounded
 * concurrency via side-effect-free `prefetchLatestSessionTail`, serializes reads
 * per owner so a newer watermark never certifies a coalesced older GET, mirrors
 * live `$sessionStates` updates for both main-pane and tiled chats (0 REST calls,
 * with clarify projection stripped and weak array dedupe), and serves synchronous
 * exact-scope O(1) RAM reads to `provisionalTranscriptPaint` so switching between
 * any of the 6 bots paints real messages in 1 frame (<16 ms, 0 network RTTs) while
 * authoritative activation/fetch runs behind the submit-hold safety gate.
 */

export const BOT_SYNC_TAIL_MESSAGES = 60
export const BOT_SYNC_MAX_BOTS = 8
export const BOT_SYNC_MAX_CONCURRENT = 2
export const BOT_SYNC_MAX_ENTRIES = 16
export const BOT_SYNC_ERROR_COOLDOWN_MS = 15_000
export const BOT_SYNC_DEFAULT_BOOT_DELAY_MS = 150

export interface BotSyncEntry {
  connectionId: string
  fetchedAt: number
  messages: ChatMessage[]
  profile: string
  registryId: string | null
  source: 'boot-prefetch' | 'roster-delta' | 'ws-live' | 'rest-open'
  storedSessionId: string
  tailWriteVersion: number
  watermark: string | null
}

interface OwnerTipRecord {
  connectionId: string
  profile: string
  registryId: string
  tipId: string
  watermark: string
}

interface NormalizedScope {
  connectionId: string
  profile: string
}

interface PendingHydrationJob {
  connectionId: string
  fresh: boolean
  profile: string
  registryId: string
  source: 'boot-prefetch' | 'roster-delta'
  tipId: string
  watermark: string
}

const entriesByScopedId = new Map<string, BotSyncEntry>()
const latestTipByOwner = new Map<string, OwnerTipRecord>()
const entryRevisionByScopedKey = new Map<string, number>()
const dropGenerationByScopedKey = new Map<string, number>()
const dropGenerationBySessionId = new Map<string, number>()
const activeOwners = new Set<string>()
const pendingJobByOwner = new Map<string, PendingHydrationJob>()
const failedUntilByOwner = new Map<string, number>()

let storeGeneration = 0
let revisionCounter = 0

function normalizeScope(scope?: TranscriptTailScope): NormalizedScope | null {
  if (!scope) {
    return null
  }

  if (typeof scope === 'string') {
    const profile = scope.trim()

    return profile ? { connectionId: '', profile: normalizeProfileKey(profile) } : null
  }

  const profile = (scope.profile ?? '').trim()

  if (!profile) {
    return null
  }

  return {
    connectionId: (scope.connectionId ?? '').trim(),
    profile: normalizeProfileKey(profile)
  }
}

function ownerKey(connectionId: string, profile: string): string {
  return JSON.stringify([connectionId.trim(), normalizeProfileKey(profile)])
}

function scopedSessionKey(connectionId: string, profile: string, storedSessionId: string): string {
  return JSON.stringify([connectionId.trim(), normalizeProfileKey(profile), storedSessionId.trim()])
}

function bumpEntryRevision(key: string): number {
  revisionCounter += 1
  entryRevisionByScopedKey.set(key, revisionCounter)

  return revisionCounter
}

function currentDropSignature(scopedKey: string, storedSessionId: string): string {
  const scopedDrop = dropGenerationByScopedKey.get(scopedKey) ?? 0
  const idDrop = dropGenerationBySessionId.get(storedSessionId) ?? 0

  return `${storeGeneration}:${scopedDrop}:${idDrop}`
}

function trimAndRepairMessages(messages: readonly ChatMessage[]): ChatMessage[] {
  const sliced = messages.length > BOT_SYNC_TAIL_MESSAGES ? messages.slice(-BOT_SYNC_TAIL_MESSAGES) : [...messages]

  return sliced.map(withUniqueToolCallIdsWithinMessage)
}

function touchEntry(key: string, entry: BotSyncEntry): void {
  entriesByScopedId.delete(key)
  entriesByScopedId.set(key, entry)

  while (entriesByScopedId.size > BOT_SYNC_MAX_ENTRIES) {
    const oldestKey = entriesByScopedId.keys().next().value

    if (oldestKey === undefined) {
      break
    }

    entriesByScopedId.delete(oldestKey)
  }
}

function rosterTipId(entry: BotRosterCanonicalEntry): string | null {
  const tip = (entry.resolvedId ?? entry.canonicalId ?? '').trim()

  return tip || null
}

function entryStillMatchesTailVersion(entry: BotSyncEntry): boolean {
  const scope: TranscriptTailScope = entry.connectionId
    ? { connectionId: entry.connectionId, profile: entry.profile }
    : { profile: entry.profile }

  return getTranscriptTailWriteVersion(entry.storedSessionId, scope) === entry.tailWriteVersion
}

function hasBusyRuntimeForSession(connectionId: string, profile: string, storedSessionId: string): boolean {
  const targetConn = connectionId.trim()
  const targetProf = normalizeProfileKey(profile)
  const states = $sessionStates.get()

  for (const [runtimeId, state] of Object.entries(states)) {
    if (!state?.busy || (state.storedSessionId ?? '').trim() !== storedSessionId) {
      continue
    }

    const owner = runtimeSessionOwner(runtimeId)
    const ownerConn = owner && typeof owner === 'object' ? (owner.connectionId ?? '').trim() : ''
    const rawProf = owner && typeof owner === 'object' ? (owner.targetProfile ?? owner.profile ?? '').trim() : ''

    if (ownerConn === targetConn && rawProf && normalizeProfileKey(rawProf) === targetProf) {
      return true
    }
  }

  for (const tile of $sessionTiles.get()) {
    const runtimeId = (tile.runtimeId ?? '').trim()
    const state = runtimeId ? states[runtimeId] : undefined

    if (!state?.busy || (state.storedSessionId ?? '').trim() !== storedSessionId) {
      continue
    }

    const tileConn = (tile.ownerRoute?.connectionId ?? '').trim()
    const rawProf = (tile.ownerRoute?.targetProfile ?? tile.ownerRoute?.profile ?? '').trim()

    if (tileConn === targetConn && rawProf && normalizeProfileKey(rawProf) === targetProf) {
      return true
    }
  }

  return false
}

/**
 * True when `(storedSessionId, scope)` matches a canonical bot currently tracked
 * by the roster sync store. Lets foreground opens avoid polluting the bounded
 * 16-entry bot cache with ordinary non-bot sessions.
 */
export function isTrackedBotSyncSession(storedSessionId: string, scope?: TranscriptTailScope): boolean {
  const id = storedSessionId.trim()
  const norm = normalizeScope(scope)

  if (!id || !norm || !norm.connectionId) {
    return false
  }

  const ownerRec = latestTipByOwner.get(ownerKey(norm.connectionId, norm.profile))

  return Boolean(ownerRec && ownerRec.tipId === id)
}

/** Current monotonic revision for `(storedSessionId, scope)` so callers can
 *  detect concurrent roster/live updates that landed while a foreground GET ran. */
export function getBotSyncEntryRevision(storedSessionId: string, scope?: TranscriptTailScope): number {
  const id = storedSessionId.trim()
  const norm = normalizeScope(scope)

  if (!id || !norm) {
    return 0
  }

  return entryRevisionByScopedKey.get(scopedSessionKey(norm.connectionId, norm.profile, id)) ?? 0
}

/** All exact owner routes claiming `storedSessionId` in either the live roster
 *  or hot sync store. Used by deletion twin-safety (`canClearId`) so deleting a
 *  same-ID session on another owner never sweeps a never-opened bot's tail. */
export function getBotSyncOwnerRoutesForSession(storedSessionId: string): SessionOwnerRoute[] {
  const id = storedSessionId.trim()

  if (!id) {
    return []
  }

  const routes: SessionOwnerRoute[] = []
  const seen = new Set<string>()
  const addRoute = (connectionId: string, profile: string): void => {
    const conn = connectionId.trim()
    const prof = normalizeProfileKey(profile)

    if (!conn || !prof) {
      return
    }

    const key = ownerKey(conn, prof)

    if (seen.has(key)) {
      return
    }

    seen.add(key)
    routes.push({ connectionId: conn, profile: prof, targetProfile: prof })
  }

  for (const row of $botRosterCanonicalRows.get()) {
    const canonicalId = (row.canonicalId ?? '').trim()
    const resolvedId = (row.resolvedId ?? '').trim()

    if (canonicalId === id || resolvedId === id) {
      const conn = (row.connectionId ?? '').trim()
      const prof = (row.targetProfile ?? row.profile ?? '').trim()

      if (conn && prof) {
        addRoute(conn, prof)
      }
    }
  }

  for (const ownerRec of latestTipByOwner.values()) {
    if (ownerRec.tipId === id || ownerRec.registryId === id) {
      addRoute(ownerRec.connectionId, ownerRec.profile)
    }
  }

  for (const entry of entriesByScopedId.values()) {
    if (entry.storedSessionId === id && entry.connectionId) {
      addRoute(entry.connectionId, entry.profile)
    }
  }

  return routes
}

/**
 * Synchronous exact-scope O(1) RAM lookup for `provisionalTranscriptPaint`.
 * Requires an exact `(connectionId, profile, storedSessionId)` match — never
 * falls back across connections when `connectionId` is omitted, so a local
 * profile-only lookup can never paint a remote gateway's conversation.
 */
export function getHotBotSyncTail(storedSessionId: string, scope?: TranscriptTailScope): ChatMessage[] | null {
  const id = storedSessionId.trim()
  const norm = normalizeScope(scope)

  if (!id || !norm) {
    return null
  }

  const key = scopedSessionKey(norm.connectionId, norm.profile, id)
  const exact = entriesByScopedId.get(key)

  if (exact && exact.messages.length > 0 && entryStillMatchesTailVersion(exact)) {
    return exact.messages
  }

  return null
}

/**
 * Update the hot in-memory store directly from live WS / REST messages (0 extra
 * REST calls). Preserves strict `(connectionId, profile, storedSessionId)` scoping
 * and bumps the entry revision so any older in-flight prefetch cannot overwrite it.
 */
export function recordLiveBotSyncMessages(
  storedSessionId: string,
  scope: TranscriptTailScope | undefined,
  messages: readonly ChatMessage[],
  opts?: {
    now?: number
    source?: BotSyncEntry['source']
    watermark?: string | null
  }
): void {
  const id = storedSessionId.trim()
  const norm = normalizeScope(scope)

  if (!id || !norm || messages.length === 0) {
    return
  }

  const key = scopedSessionKey(norm.connectionId, norm.profile, id)
  const existing = entriesByScopedId.get(key)
  const trimmed = trimAndRepairMessages(messages)
  const now = opts?.now ?? Date.now()
  const versionScope: TranscriptTailScope = norm.connectionId
    ? { connectionId: norm.connectionId, profile: norm.profile }
    : { profile: norm.profile }

  bumpEntryRevision(key)

  touchEntry(key, {
    connectionId: norm.connectionId,
    fetchedAt: now,
    messages: trimmed,
    profile: norm.profile,
    registryId: existing?.registryId ?? null,
    source: opts?.source ?? 'ws-live',
    storedSessionId: id,
    tailWriteVersion: getTranscriptTailWriteVersion(id, versionScope),
    watermark: opts?.watermark !== undefined ? opts.watermark : (existing?.watermark ?? null)
  })
}

/**
 * Drop a session from the hot RAM store AND invalidate any queued or in-flight
 * background prefetch for it so a late response cannot resurrect deleted data.
 *
 * Scoped drops (including a profile-only scope `{ profile }` / `'default'`)
 * target ONLY that exact key; only an explicitly unscoped drop (`scope === undefined`)
 * sweeps across all connections.
 */
export function dropBotSyncEntry(storedSessionId: string, scope?: TranscriptTailScope): void {
  const id = storedSessionId.trim()

  if (!id) {
    return
  }

  if (scope !== undefined) {
    const norm = normalizeScope(scope)

    if (!norm) {
      return
    }

    const key = scopedSessionKey(norm.connectionId, norm.profile, id)

    entriesByScopedId.delete(key)
    bumpEntryRevision(key)
    dropGenerationByScopedKey.set(key, (dropGenerationByScopedKey.get(key) ?? 0) + 1)

    if (norm.connectionId) {
      const oKey = ownerKey(norm.connectionId, norm.profile)
      const queued = pendingJobByOwner.get(oKey)

      if (queued && queued.tipId === id) {
        pendingJobByOwner.delete(oKey)
      }

      const ownerRec = latestTipByOwner.get(oKey)

      if (ownerRec && ownerRec.tipId === id) {
        latestTipByOwner.delete(oKey)
      }
    }

    return
  }

  // Explicitly unscoped drop (confirmed deletion with no cross-owner twin): sweep every scope of `id`.
  dropGenerationBySessionId.set(id, (dropGenerationBySessionId.get(id) ?? 0) + 1)

  for (const [key, entry] of entriesByScopedId) {
    if (entry.storedSessionId === id) {
      entriesByScopedId.delete(key)
      bumpEntryRevision(key)
      dropGenerationByScopedKey.set(key, (dropGenerationByScopedKey.get(key) ?? 0) + 1)
    }
  }

  for (const [oKey, queued] of pendingJobByOwner) {
    if (queued.tipId === id) {
      pendingJobByOwner.delete(oKey)
      const scopedKey = scopedSessionKey(queued.connectionId, queued.profile, id)
      dropGenerationByScopedKey.set(scopedKey, (dropGenerationByScopedKey.get(scopedKey) ?? 0) + 1)
    }
  }

  for (const [oKey, ownerRec] of latestTipByOwner) {
    if (ownerRec.tipId === id || ownerRec.registryId === id) {
      latestTipByOwner.delete(oKey)
    }
  }
}

/**
 * Wipe the entire store and bump `storeGeneration` so EVERY queued and
 * in-flight prefetch from the previous gateway/connection is invalidated.
 */
export function clearBotSyncStore(): void {
  storeGeneration += 1
  entriesByScopedId.clear()
  latestTipByOwner.clear()
  entryRevisionByScopedKey.clear()
  dropGenerationByScopedKey.clear()
  dropGenerationBySessionId.clear()
  pendingJobByOwner.clear()
  failedUntilByOwner.clear()
}

export interface BotSyncStats {
  activeOwnerCount: number
  entryCount: number
  pendingOwnerCount: number
  trackedOwners: number
}

export function getBotSyncStats(): BotSyncStats {
  return {
    activeOwnerCount: activeOwners.size,
    entryCount: entriesByScopedId.size,
    pendingOwnerCount: pendingJobByOwner.size,
    trackedOwners: latestTipByOwner.size
  }
}

export interface StartBotCanonicalSyncOptions {
  /** Initial boot yield so the active chat renders before background pre-hydration starts. */
  bootDelayMs?: number
  /** Injectable clock for deterministic unit tests. */
  clock?: () => number
  /** Injectable side-effect-free tail fetcher (defaults to `prefetchLatestSessionTail`). */
  fetchPage?: typeof prefetchLatestSessionTail
  /** Max bots to pre-hydrate per roster snapshot (default 8, covers all 6 bots). */
  maxBots?: number
  /** Max concurrent background fetches across distinct owners (default 2). */
  maxConcurrent?: number
}

/**
 * Mount the background 6-bot canonical tail sync lifecycle:
 *  1. Watches `$botRosterCanonicalRows` — reconciles full owner membership on
 *     every snapshot (including `[]`), hydrates all roster bots once after boot
 *     yield, serializes reads per owner (passing `{ fresh: true }` on superseding
 *     watermarks), checks tail-write version & busy live state before commit, and
 *     handles authoritative empty pages by evicting stale tails.
 *  2. Watches `$sessionStates` — mirrors sanitized live WS message updates for
 *     BOTH the active main-pane session AND tiled sessions straight into hot RAM
 *     + durable tail cache with 0 REST calls using WeakMap-backed dedupe.
 *
 * Returns a `dispose()` teardown function.
 */
export function startBotCanonicalSync(opts?: StartBotCanonicalSyncOptions): () => void {
  const bootDelayMs = opts?.bootDelayMs ?? BOT_SYNC_DEFAULT_BOOT_DELAY_MS
  const now = opts?.clock ?? Date.now
  const fetchPage = opts?.fetchPage ?? prefetchLatestSessionTail
  const maxBots = opts?.maxBots ?? BOT_SYNC_MAX_BOTS
  const maxConcurrent = Math.max(1, opts?.maxConcurrent ?? BOT_SYNC_MAX_CONCURRENT)

  let disposed = false
  let instanceGeneration = 0
  let bootTimer: ReturnType<typeof setTimeout> | null = null
  let bootSettled = bootDelayMs <= 0
  let activeCount = 0
  // WeakMap keyed on the immutable messages array ref so evicted/closed transcripts
  // are immediately eligible for GC without retaining full message arrays.
  const mirroredMessagesMeta = new WeakMap<readonly ChatMessage[], { busy: boolean; storedId: string }>()

  const evictRotatedTip = (oKey: string, prevTipId: string, connectionId: string, profile: string): void => {
    dropBotSyncEntry(prevTipId, { connectionId, profile })
    dropTranscriptTail(prevTipId, { connectionId, profile })
    const queued = pendingJobByOwner.get(oKey)

    if (queued && queued.tipId === prevTipId) {
      pendingJobByOwner.delete(oKey)
    }
  }

  const pickNextPendingJob = (): [string, PendingHydrationJob] | null => {
    for (const [oKey, job] of pendingJobByOwner) {
      if (!activeOwners.has(oKey)) {
        pendingJobByOwner.delete(oKey)

        return [oKey, job]
      }
    }

    return null
  }

  const pumpQueue = (): void => {
    if (disposed || !bootSettled) {
      return
    }

    while (activeCount < maxConcurrent) {
      const next = pickNextPendingJob()

      if (!next) {
        break
      }

      const [oKey, job] = next

      // Skip if owner has already moved on to a newer tip or watermark while queued.
      const latestOwner = latestTipByOwner.get(oKey)

      if (!latestOwner || latestOwner.tipId !== job.tipId || latestOwner.watermark !== job.watermark) {
        continue
      }

      const scopedKey = scopedSessionKey(job.connectionId, job.profile, job.tipId)
      const existing = entriesByScopedId.get(scopedKey)

      if (existing && existing.watermark === job.watermark && entryStillMatchesTailVersion(existing)) {
        continue
      }

      activeCount += 1
      activeOwners.add(oKey)
      const runInstanceGen = instanceGeneration
      const restScope = { connectionId: job.connectionId, profile: job.profile }
      const startDropSig = currentDropSignature(scopedKey, job.tipId)
      const startRevision = entryRevisionByScopedKey.get(scopedKey) ?? 0
      const startTailVersion = getTranscriptTailWriteVersion(job.tipId, restScope)

      void (async () => {
        try {
          const page = await fetchPage(job.tipId, restScope, job.fresh ? { fresh: true, passive: true } : { passive: true })

          if (disposed || runInstanceGen !== instanceGeneration) {
            return
          }

          // Abort if store was cleared or this entry/id was deleted while fetch was in flight.
          if (currentDropSignature(scopedKey, job.tipId) !== startDropSig) {
            return
          }

          // Abort if a peer window mutated/deleted this key or a profile rename happened while GET ran.
          if (getTranscriptTailWriteVersion(job.tipId, restScope) !== startTailVersion) {
            return
          }

          // Require BOTH tip and watermark to still match the latest roster state before committing.
          const currentOwner = latestTipByOwner.get(oKey)

          if (!currentOwner || currentOwner.tipId !== job.tipId || currentOwner.watermark !== job.watermark) {
            return
          }

          // `null` = unsupported/orderless backend (skip without evicting or treating as empty).
          if (!page || (page.session_id && page.session_id !== job.tipId)) {
            return
          }

          // Abort if a newer live WS write or foreground open updated this entry while fetch was in flight.
          if ((entryRevisionByScopedKey.get(scopedKey) ?? 0) !== startRevision) {
            return
          }

          // Preserve an actively streaming runtime's live tail rather than replacing it with an older REST snapshot.
          if (hasBusyRuntimeForSession(job.connectionId, job.profile, job.tipId)) {
            return
          }

          const chatMessages = trimAndRepairMessages(toChatMessages(page.messages))

          if (chatMessages.length === 0) {
            // Authoritative empty transcript (e.g., rewound last turn): evict stale durable tail
            // and stamp the empty watermark so unchanged roster polls don't loop-fetch.
            dropTranscriptTail(job.tipId, restScope)
            bumpEntryRevision(scopedKey)
            touchEntry(scopedKey, {
              connectionId: job.connectionId,
              fetchedAt: now(),
              messages: [],
              profile: job.profile,
              registryId: job.registryId,
              source: job.source,
              storedSessionId: job.tipId,
              tailWriteVersion: getTranscriptTailWriteVersion(job.tipId, restScope),
              watermark: job.watermark
            })
            failedUntilByOwner.delete(oKey)

            return
          }

          saveTranscriptTail(job.tipId, chatMessages, restScope)
          bumpEntryRevision(scopedKey)
          touchEntry(scopedKey, {
            connectionId: job.connectionId,
            fetchedAt: now(),
            messages: chatMessages,
            profile: job.profile,
            registryId: job.registryId,
            source: job.source,
            storedSessionId: job.tipId,
            tailWriteVersion: getTranscriptTailWriteVersion(job.tipId, restScope),
            watermark: job.watermark
          })

          failedUntilByOwner.delete(oKey)
        } catch {
          if (!disposed && runInstanceGen === instanceGeneration && currentDropSignature(scopedKey, job.tipId) === startDropSig) {
            failedUntilByOwner.set(oKey, now() + BOT_SYNC_ERROR_COOLDOWN_MS)
          }
        } finally {
          activeOwners.delete(oKey)
          activeCount = Math.max(0, activeCount - 1)
          pumpQueue()
        }
      })()
    }
  }

  const enqueueFromRoster = (rows: readonly BotRosterCanonicalEntry[]): void => {
    if (disposed) {
      return
    }

    const currentTime = now()
    let seenOwners = 0
    const nextOwners = new Set<string>()

    for (const row of rows) {
      if (seenOwners >= maxBots) {
        break
      }

      const connId = (row.connectionId ?? '').trim()
      const rawProf = (row.targetProfile ?? row.profile ?? '').trim()
      const tipId = rosterTipId(row)
      const registryId = (row.canonicalId ?? '').trim()

      if (!connId || !rawProf || !tipId || !registryId) {
        continue
      }

      const prof = normalizeProfileKey(rawProf)
      const oKey = ownerKey(connId, prof)

      if (nextOwners.has(oKey)) {
        continue
      }

      nextOwners.add(oKey)
      seenOwners += 1

      const watermark = botRosterCanonicalFingerprint(row) ?? `id:${connId}:${prof}:${registryId}:${tipId}`
      const prevOwner = latestTipByOwner.get(oKey)

      if (prevOwner && prevOwner.tipId !== tipId) {
        evictRotatedTip(oKey, prevOwner.tipId, connId, prof)
      }

      latestTipByOwner.set(oKey, { connectionId: connId, profile: prof, registryId, tipId, watermark })

      const scopedKey = scopedSessionKey(connId, prof, tipId)
      const existing = entriesByScopedId.get(scopedKey)

      if (existing && existing.watermark === watermark && entryStillMatchesTailVersion(existing)) {
        continue
      }

      const failedUntil = failedUntilByOwner.get(oKey) ?? 0

      if (failedUntil > currentTime) {
        continue
      }

      const alreadyQueued = pendingJobByOwner.get(oKey)

      if (alreadyQueued && alreadyQueued.tipId === tipId && alreadyQueued.watermark === watermark) {
        continue
      }

      const isSupersedingRead = activeOwners.has(oKey) || Boolean(prevOwner)

      pendingJobByOwner.set(oKey, {
        connectionId: connId,
        fresh: isSupersedingRead,
        profile: prof,
        registryId,
        source: prevOwner ? 'roster-delta' : 'boot-prefetch',
        tipId,
        watermark
      })
    }

    // Reconcile removed/archived bots on every full snapshot (including `[]`) so
    // withdrawn owners stop mirroring and their queued/in-flight reads abort cleanly.
    for (const [oKey, prevOwner] of Array.from(latestTipByOwner.entries())) {
      if (!nextOwners.has(oKey)) {
        latestTipByOwner.delete(oKey)
        pendingJobByOwner.delete(oKey)
        failedUntilByOwner.delete(oKey)
        const prevScopedKey = scopedSessionKey(prevOwner.connectionId, prevOwner.profile, prevOwner.tipId)
        dropGenerationByScopedKey.set(prevScopedKey, (dropGenerationByScopedKey.get(prevScopedKey) ?? 0) + 1)
      }
    }

    pumpQueue()
  }

  const mirrorCandidateRuntime = (
    runtimeId: string,
    expectedStoredId: string,
    connId: string,
    prof: string,
    states: Record<string, { busy?: boolean; messages: ChatMessage[]; storedSessionId?: string | null }>
  ): void => {
    const ownerRecord = latestTipByOwner.get(ownerKey(connId, prof))

    if (!ownerRecord || ownerRecord.tipId !== expectedStoredId) {
      return
    }

    const state = states[runtimeId]

    if (!state || state.messages.length === 0) {
      return
    }

    // Reject mismatched pre-rekey states during session rotation: the live state's
    // own `storedSessionId` MUST match the canonical tip before writing either cache.
    const stateStoredId = (state.storedSessionId ?? '').trim()

    if (!stateStoredId || stateStoredId !== expectedStoredId) {
      return
    }

    const isBusy = Boolean(state.busy)
    const prevMeta = mirroredMessagesMeta.get(state.messages)

    if (prevMeta && prevMeta.busy === isBusy && prevMeta.storedId === stateStoredId) {
      return
    }

    mirroredMessagesMeta.set(state.messages, { busy: isBusy, storedId: stateStoredId })

    // Strip any synthetic pending clarify projection before caching in RAM or durable storage
    // so an expired clarify prompt can never repaint on a later provisional switch.
    const cacheableMessages = stripPendingClarifyProjectionForCache(
      state.messages,
      $clarifyRequests.get()[runtimeId]?.requestId
    )

    if (cacheableMessages.length === 0) {
      return
    }

    const restScope = { connectionId: connId, profile: prof }

    // Write durable storage BEFORE recording into RAM so `tailWriteVersion` captures the write.
    if (!isBusy) {
      saveTranscriptTail(stateStoredId, cacheableMessages, restScope)
    }

    recordLiveBotSyncMessages(stateStoredId, restScope, cacheableMessages, {
      now: now(),
      source: 'ws-live',
      watermark: ownerRecord.watermark
    })
  }

  const mirrorLiveSessionStates = (): void => {
    if (disposed || latestTipByOwner.size === 0) {
      return
    }

    const states = $sessionStates.get()
    const visitedRuntimes = new Set<string>()

    // 1. Active main-pane Bot Chat (normal roster clicks open in main and remove any tile).
    const activeRuntimeId = ($activeSessionId.get() ?? '').trim()

    if (activeRuntimeId && states[activeRuntimeId]) {
      const activeState = states[activeRuntimeId]
      const activeStoredId = (activeState.storedSessionId ?? '').trim()
      const owner = runtimeSessionOwner(activeRuntimeId)
      const connId = owner && typeof owner === 'object' ? (owner.connectionId ?? '').trim() : ''
      const rawProf = owner && typeof owner === 'object' ? (owner.targetProfile ?? owner.profile ?? '').trim() : ''

      if (activeStoredId && connId && rawProf) {
        visitedRuntimes.add(activeRuntimeId)
        mirrorCandidateRuntime(activeRuntimeId, activeStoredId, connId, normalizeProfileKey(rawProf), states)
      }
    }

    // 2. Open / hot-hidden tiled Bot Chats.
    const tiles = $sessionTiles.get()

    for (const tile of tiles) {
      const runtimeId = (tile.runtimeId ?? '').trim()

      if (!runtimeId || visitedRuntimes.has(runtimeId)) {
        continue
      }

      const storedId = (tile.storedSessionId ?? '').trim()
      const connId = (tile.ownerRoute?.connectionId ?? '').trim()
      const rawProf = (tile.ownerRoute?.targetProfile ?? tile.ownerRoute?.profile ?? '').trim()

      if (!storedId || !connId || !rawProf) {
        continue
      }

      visitedRuntimes.add(runtimeId)
      mirrorCandidateRuntime(runtimeId, storedId, connId, normalizeProfileKey(rawProf), states)
    }
  }

  const unsubRoster = $botRosterCanonicalRows.listen((rows: readonly BotRosterCanonicalEntry[]) => {
    enqueueFromRoster(rows)
  })
  const unsubStates = $sessionStates.listen(() => {
    mirrorLiveSessionStates()
  })

  // Seed immediately from any roster rows already published before mount.
  const initialRows = $botRosterCanonicalRows.get()

  if (initialRows.length > 0) {
    enqueueFromRoster(initialRows)
  }

  if (!bootSettled) {
    bootTimer = setTimeout(() => {
      bootTimer = null
      bootSettled = true
      pumpQueue()
    }, bootDelayMs)
  }

  return () => {
    disposed = true
    instanceGeneration += 1
    unsubRoster()
    unsubStates()

    if (bootTimer !== null) {
      clearTimeout(bootTimer)
      bootTimer = null
    }

    pendingJobByOwner.clear()
  }
}
