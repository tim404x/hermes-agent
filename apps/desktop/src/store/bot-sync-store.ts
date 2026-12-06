import { getLatestSessionMessages } from '@/api/sessions'
import { type ChatMessage, toChatMessages, withUniqueToolCallIdsWithinMessage } from '@/lib/chat-messages'
import {
  $botRosterCanonicalRows,
  type BotRosterCanonicalEntry,
  botRosterCanonicalFingerprint
} from '@/store/bot-roster-canonical'
import { normalizeProfileKey } from '@/store/profile'
import { $sessionStates, $sessionTiles } from '@/store/session-states'
import {
  dropTranscriptTail,
  getTranscriptTailWriteVersion,
  saveTranscriptTail,
  type TranscriptTailScope
} from '@/store/transcript-tail-cache'

export type BotSyncMessagesPage = Awaited<ReturnType<typeof getLatestSessionMessages>>

/**
 * Local-first 6-bot canonical tail sync store (Wave 4B).
 *
 * Keeps the latest canonical conversation tails (up to 60 messages + wire
 * response + owner/lineage tip watermark) hot in renderer RAM for all roster
 * bots (up to 8 bots, covering all 6 Hub bots). Hydrates once in the
 * background at Desktop boot with bounded concurrency, keeps tails hot via
 * live `$sessionStates` updates (0 REST calls for attached panes) and
 * incremental roster watermark refreshes (for detached background bots), and
 * serves synchronous O(1) RAM reads to `provisionalTranscriptPaint` so
 * switching between any of the 6 bots paints real messages in 1 frame (<16 ms,
 * 0 network RTTs) while `session.activate` + tip validation run asynchronously
 * behind the submit-hold safety gate.
 */

export const BOT_SYNC_TAIL_MESSAGES = 60
export const BOT_SYNC_MAX_BOTS = 8
export const BOT_SYNC_MAX_CONCURRENT = 2
export const BOT_SYNC_MAX_ENTRIES = 16
export const BOT_SYNC_ERROR_COOLDOWN_MS = 15_000
export const BOT_SYNC_FRESH_PAGE_MAX_AGE_MS = 30_000
export const BOT_SYNC_DEFAULT_BOOT_DELAY_MS = 150

export interface BotSyncEntry {
  connectionId: string
  fetchedAt: number
  messages: ChatMessage[]
  page: BotSyncMessagesPage | null
  profile: string
  registryId: string | null
  source: 'boot-prefetch' | 'roster-delta' | 'ws-live' | 'rest-open'
  storedSessionId: string
  tailWriteVersion: number
  watermark: string | null
}

interface OwnerTipRecord {
  registryId: string
  tipId: string
  watermark: string
}

const entriesByScopedId = new Map<string, BotSyncEntry>()
const latestTipByOwner = new Map<string, OwnerTipRecord>()
const inFlightByKey = new Map<string, Promise<void>>()
const failedUntilByOwner = new Map<string, number>()

/** Normalized scope parts extracted from a `TranscriptTailScope`. */
interface NormalizedScope {
  connectionId: string
  profile: string
}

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

function findCurrentRosterRow(connectionId: string, profile: string): BotRosterCanonicalEntry | null {
  const targetConnection = connectionId.trim()
  const targetProfile = normalizeProfileKey(profile)

  for (const row of $botRosterCanonicalRows.get()) {
    const rowConn = (row.connectionId ?? '').trim()
    const rowProfile = normalizeProfileKey(row.targetProfile ?? row.profile)

    if (rowConn === targetConnection && rowProfile === targetProfile) {
      return row
    }
  }

  return null
}

function entryStillMatchesTailVersion(entry: BotSyncEntry): boolean {
  const scope: TranscriptTailScope = entry.connectionId
    ? { connectionId: entry.connectionId, profile: entry.profile }
    : { profile: entry.profile }

  return getTranscriptTailWriteVersion(entry.storedSessionId, scope) === entry.tailWriteVersion
}

/**
 * Synchronous O(1) RAM lookup for `provisionalTranscriptPaint`.
 * Returns null if the session is not in the hot in-memory store or scope lacks
 * an explicit owner profile.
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

  // Fallback when caller omitted connectionId on a single-connection local scope:
  // only match if there is a unique entry for (profile, id) to avoid cross-host leaks.
  if (!norm.connectionId) {
    let matched: BotSyncEntry | null = null

    for (const candidate of entriesByScopedId.values()) {
      if (
        candidate.profile === norm.profile &&
        candidate.storedSessionId === id &&
        candidate.messages.length > 0 &&
        entryStillMatchesTailVersion(candidate)
      ) {
        if (matched) {
          return null
        }

        matched = candidate
      }
    }

    return matched?.messages ?? null
  }

  return null
}

/**
 * Return a fresh wire `SessionMessagesResponse` for warm activation fast-path
 * reuse ONLY when the cached page is within `maxAgeMs` AND its owner's current
 * roster watermark has not advanced since it was fetched. Always paired with
 * `earlyPersistedMatchesActivation` fail-closed parity checking.
 */
export function getFreshBotSyncPage(
  storedSessionId: string,
  scope?: TranscriptTailScope,
  opts?: { maxAgeMs?: number; now?: number }
): BotSyncMessagesPage | null {
  const id = storedSessionId.trim()
  const norm = normalizeScope(scope)

  if (!id || !norm || !norm.connectionId) {
    return null
  }

  const key = scopedSessionKey(norm.connectionId, norm.profile, id)
  const entry = entriesByScopedId.get(key)

  if (!entry || !entry.page || !entry.watermark || !entryStillMatchesTailVersion(entry)) {
    return null
  }

  const now = opts?.now ?? Date.now()
  const maxAgeMs = opts?.maxAgeMs ?? BOT_SYNC_FRESH_PAGE_MAX_AGE_MS

  if (now - entry.fetchedAt > maxAgeMs) {
    return null
  }

  const currentRow = findCurrentRosterRow(norm.connectionId, norm.profile)

  if (!currentRow) {
    return null
  }

  if (rosterTipId(currentRow) !== id) {
    return null
  }

  if (botRosterCanonicalFingerprint(currentRow) !== entry.watermark) {
    return null
  }

  return entry.page
}

/**
 * Update the hot in-memory store directly from live WS / REST messages (0 extra
 * REST calls). Preserves strict `(connectionId, profile, storedSessionId)` scoping.
 */
export function recordLiveBotSyncMessages(
  storedSessionId: string,
  scope: TranscriptTailScope | undefined,
  messages: readonly ChatMessage[],
  opts?: {
    now?: number
    page?: BotSyncMessagesPage | null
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

  touchEntry(key, {
    connectionId: norm.connectionId,
    fetchedAt: now,
    messages: trimmed,
    page: opts?.page !== undefined ? opts.page : null,
    profile: norm.profile,
    registryId: existing?.registryId ?? null,
    source: opts?.source ?? 'ws-live',
    storedSessionId: id,
    tailWriteVersion: getTranscriptTailWriteVersion(id, versionScope),
    watermark: opts?.watermark !== undefined ? opts.watermark : (existing?.watermark ?? null)
  })
}

export function dropBotSyncEntry(storedSessionId: string, scope?: TranscriptTailScope): void {
  const id = storedSessionId.trim()

  if (!id) {
    return
  }

  const norm = normalizeScope(scope)

  if (norm && norm.connectionId) {
    entriesByScopedId.delete(scopedSessionKey(norm.connectionId, norm.profile, id))

    return
  }

  for (const [key, entry] of entriesByScopedId) {
    if (entry.storedSessionId === id && (!norm || entry.profile === norm.profile)) {
      entriesByScopedId.delete(key)
    }
  }
}

export function clearBotSyncStore(): void {
  entriesByScopedId.clear()
  latestTipByOwner.clear()
  inFlightByKey.clear()
  failedUntilByOwner.clear()
}

export interface BotSyncStats {
  entryCount: number
  inFlightCount: number
  trackedOwners: number
}

export function getBotSyncStats(): BotSyncStats {
  return {
    entryCount: entriesByScopedId.size,
    inFlightCount: inFlightByKey.size,
    trackedOwners: latestTipByOwner.size
  }
}

export interface StartBotCanonicalSyncOptions {
  /** Initial boot yield so the active chat renders before background pre-hydration starts. */
  bootDelayMs?: number
  /** Injectable clock for deterministic unit tests. */
  clock?: () => number
  /** Injectable tail fetcher (defaults to `getLatestSessionMessages`). */
  fetchPage?: typeof getLatestSessionMessages
  /** Max bots to pre-hydrate per roster snapshot (default 8, covers all 6 bots). */
  maxBots?: number
  /** Max concurrent background fetches (default 2). */
  maxConcurrent?: number
}

interface PendingHydrationJob {
  connectionId: string
  profile: string
  registryId: string
  source: 'boot-prefetch' | 'roster-delta'
  tipId: string
  watermark: string
}

/**
 * Mount the background 6-bot canonical tail sync lifecycle:
 *  1. Watches `$botRosterCanonicalRows` — hydrates all roster bots once after
 *     boot yield, and incrementally refreshes any bot whose canonical tip or
 *     activity watermark advances (Telegram/cron/bot-to-bot replies, compaction).
 *  2. Watches `$sessionStates` — mirrors live WS message updates for any open
 *     or hot-hidden canonical bot pane straight into hot RAM + durable tail
 *     cache with 0 REST calls.
 *
 * Returns a `dispose()` teardown function.
 */
export function startBotCanonicalSync(opts?: StartBotCanonicalSyncOptions): () => void {
  const bootDelayMs = opts?.bootDelayMs ?? BOT_SYNC_DEFAULT_BOOT_DELAY_MS
  const now = opts?.clock ?? Date.now
  const fetchPage = opts?.fetchPage ?? getLatestSessionMessages
  const maxBots = opts?.maxBots ?? BOT_SYNC_MAX_BOTS
  const maxConcurrent = Math.max(1, opts?.maxConcurrent ?? BOT_SYNC_MAX_CONCURRENT)

  let disposed = false
  let generation = 0
  let bootTimer: ReturnType<typeof setTimeout> | null = null
  let bootSettled = bootDelayMs <= 0
  let activeCount = 0
  const queue: PendingHydrationJob[] = []
  const queuedKeys = new Set<string>()
  const lastLiveSignatureByRuntimeId = new Map<string, string>()

  const evictRotatedTip = (oKey: string, prevTipId: string, connectionId: string, profile: string): void => {
    const oldScopedKey = scopedSessionKey(connectionId, profile, prevTipId)
    entriesByScopedId.delete(oldScopedKey)
    dropTranscriptTail(prevTipId, { connectionId, profile })
    // Clear any queued fetch for the superseded owner tip.
    for (let i = queue.length - 1; i >= 0; i -= 1) {
      const item = queue[i]

      if (ownerKey(item.connectionId, item.profile) === oKey && item.tipId === prevTipId) {
        queuedKeys.delete(`${oKey}::${item.tipId}::${item.watermark}`)
        queue.splice(i, 1)
      }
    }
  }

  const pumpQueue = (): void => {
    if (disposed || !bootSettled) {
      return
    }

    while (activeCount < maxConcurrent && queue.length > 0) {
      const job = queue.shift()!
      const jobKey = `${ownerKey(job.connectionId, job.profile)}::${job.tipId}::${job.watermark}`
      queuedKeys.delete(jobKey)

      if (inFlightByKey.has(jobKey)) {
        continue
      }

      // Skip if owner has already moved on to a newer tip or watermark while queued.
      const latestOwner = latestTipByOwner.get(ownerKey(job.connectionId, job.profile))

      if (!latestOwner || latestOwner.tipId !== job.tipId || latestOwner.watermark !== job.watermark) {
        continue
      }

      const existing = entriesByScopedId.get(scopedSessionKey(job.connectionId, job.profile, job.tipId))

      if (existing && existing.watermark === job.watermark && existing.messages.length > 0) {
        continue
      }

      activeCount += 1
      const runGeneration = generation
      const restScope = { connectionId: job.connectionId, profile: job.profile }

      const promise = (async () => {
        try {
          const page = await fetchPage(job.tipId, restScope, { passive: true })

          if (disposed || runGeneration !== generation) {
            return
          }

          // Re-verify owner hasn't rotated to a newer tip while fetch was in flight.
          const currentOwner = latestTipByOwner.get(ownerKey(job.connectionId, job.profile))

          if (!currentOwner || currentOwner.tipId !== job.tipId) {
            return
          }

          if (page.session_id && page.session_id !== job.tipId) {
            return
          }

          const chatMessages = trimAndRepairMessages(toChatMessages(page.messages))

          if (chatMessages.length === 0) {
            return
          }

          const key = scopedSessionKey(job.connectionId, job.profile, job.tipId)
          const prior = entriesByScopedId.get(key)

          // Never let a slower background REST response clobber a newer live WS write
          // that arrived for the same session while the fetch was in flight.
          if (prior && prior.source === 'ws-live' && prior.fetchedAt > now() - 2_000) {
            // Still attach the wire page if watermark matches, without regressing messages.
            if (currentOwner.watermark === job.watermark && prior.messages.length >= chatMessages.length) {
              touchEntry(key, { ...prior, watermark: job.watermark })

              return
            }
          }

          saveTranscriptTail(job.tipId, chatMessages, restScope)
          touchEntry(key, {
            connectionId: job.connectionId,
            fetchedAt: now(),
            messages: chatMessages,
            page,
            profile: job.profile,
            registryId: job.registryId,
            source: job.source,
            storedSessionId: job.tipId,
            tailWriteVersion: getTranscriptTailWriteVersion(job.tipId, restScope),
            watermark: job.watermark
          })

          failedUntilByOwner.delete(ownerKey(job.connectionId, job.profile))
        } catch {
          failedUntilByOwner.set(ownerKey(job.connectionId, job.profile), now() + BOT_SYNC_ERROR_COOLDOWN_MS)
        } finally {
          inFlightByKey.delete(jobKey)
          activeCount = Math.max(0, activeCount - 1)
          pumpQueue()
        }
      })()

      inFlightByKey.set(jobKey, promise)
    }
  }

  const enqueueFromRoster = (rows: readonly BotRosterCanonicalEntry[]): void => {
    if (disposed || rows.length === 0) {
      return
    }

    const currentTime = now()
    let seenOwners = 0
    const processedOwners = new Set<string>()

    for (const row of rows) {
      if (seenOwners >= maxBots) {
        break
      }

      const connId = (row.connectionId ?? '').trim()
      const prof = normalizeProfileKey(row.targetProfile ?? row.profile)
      const tipId = rosterTipId(row)
      const registryId = (row.canonicalId ?? '').trim()

      if (!connId || !prof || !tipId || !registryId) {
        continue
      }

      const oKey = ownerKey(connId, prof)

      if (processedOwners.has(oKey)) {
        continue
      }

      processedOwners.add(oKey)
      seenOwners += 1

      const watermark = botRosterCanonicalFingerprint(row) ?? `id:${connId}:${prof}:${registryId}:${tipId}`
      const prevOwner = latestTipByOwner.get(oKey)

      if (prevOwner && prevOwner.tipId !== tipId) {
        evictRotatedTip(oKey, prevOwner.tipId, connId, prof)
      }

      latestTipByOwner.set(oKey, { registryId, tipId, watermark })

      const scopedKey = scopedSessionKey(connId, prof, tipId)
      const existing = entriesByScopedId.get(scopedKey)

      if (existing && existing.watermark === watermark && existing.messages.length > 0) {
        continue
      }

      const failedUntil = failedUntilByOwner.get(oKey) ?? 0

      if (failedUntil > currentTime) {
        continue
      }

      const jobKey = `${oKey}::${tipId}::${watermark}`

      if (inFlightByKey.has(jobKey) || queuedKeys.has(jobKey)) {
        continue
      }

      queuedKeys.add(jobKey)
      queue.push({
        connectionId: connId,
        profile: prof,
        registryId,
        source: prevOwner ? 'roster-delta' : 'boot-prefetch',
        tipId,
        watermark
      })
    }

    pumpQueue()
  }

  const mirrorLiveSessionStates = (): void => {
    if (disposed || latestTipByOwner.size === 0) {
      return
    }

    const states = $sessionStates.get()
    const tiles = $sessionTiles.get()

    if (tiles.length === 0) {
      return
    }

    for (const tile of tiles) {
      const runtimeId = tile.runtimeId
      const storedId = (tile.storedSessionId ?? '').trim()
      const connId = (tile.ownerRoute?.connectionId ?? '').trim()
      const rawProf = (tile.ownerRoute?.targetProfile ?? tile.ownerRoute?.profile ?? '').trim()
      const prof = rawProf ? normalizeProfileKey(rawProf) : ''

      if (!runtimeId || !storedId || !connId || !prof) {
        continue
      }

      const ownerRecord = latestTipByOwner.get(ownerKey(connId, prof))

      if (!ownerRecord || ownerRecord.tipId !== storedId) {
        continue
      }

      const state = states[runtimeId]

      if (!state || state.messages.length === 0) {
        continue
      }

      const lastMsg = state.messages[state.messages.length - 1]
      const lastTextLen = Array.isArray(lastMsg?.parts)
        ? lastMsg.parts.reduce(
            (acc: number, part: unknown) =>
              acc + (part && typeof part === 'object' && 'text' in part && typeof part.text === 'string' ? part.text.length : 0),
            0
          )
        : 0
      const sig = `${storedId}|${state.messages.length}|${lastMsg?.id ?? ''}|${lastTextLen}|${state.busy ? 1 : 0}`

      if (lastLiveSignatureByRuntimeId.get(runtimeId) === sig) {
        continue
      }

      lastLiveSignatureByRuntimeId.set(runtimeId, sig)
      // Persist durable tail once the live turn settles (avoid thrashing localStorage on every token delta).
      // Write durable storage BEFORE recording into RAM so `tailWriteVersion` captures the write.
      if (!state.busy) {
        saveTranscriptTail(storedId, state.messages, { connectionId: connId, profile: prof })
      }

      recordLiveBotSyncMessages(storedId, { connectionId: connId, profile: prof }, state.messages, {
        now: now(),
        page: null,
        source: 'ws-live',
        watermark: ownerRecord.watermark
      })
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
    generation += 1
    unsubRoster()
    unsubStates()

    if (bootTimer !== null) {
      clearTimeout(bootTimer)
      bootTimer = null
    }

    queue.length = 0
    queuedKeys.clear()
    lastLiveSignatureByRuntimeId.clear()
  }
}
