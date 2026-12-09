import { backendScopeKey, registryBackendScopeKey } from '@hermes/shared'
import { useStore } from '@nanostores/react'
import { type MutableRefObject, useCallback, useEffect, useRef } from 'react'

import { enrichSessionOwnerRoute } from '@/app/chat/session-tile-owner'
import { graftRefreshedTailOntoBackfill, olderPageReader } from '@/app/chat/transcript-backfill'
import { extendRefreshPageToOverlap } from '@/app/chat/transcript-backfill-overlap'
import {
  isSessionRecentlyInterrupted,
  recentInterruptRemainingMs
} from '@/app/session/hooks/use-prompt-actions/utils'
import { sessionCreatedThisRun } from '@/app/session/hooks/use-session-actions/created-this-run'
import { preserveLocalPendingTurnMessages } from '@/app/session/hooks/use-session-actions/utils'
import { getLatestSessionMessages, type ProfileScope } from '@/hermes'
import {
  type ChatMessage,
  preserveLocalAssistantErrors,
  preserveLocalSystemNotices,
  sealOpenToolParts,
  toChatMessages
} from '@/lib/chat-messages'
import { isMissingRpcMethod } from '@/lib/gateway-rpc'
import { sessionListFingerprint, sessionMessagesSignature } from '@/lib/session-signatures'
import { latestSessionTodos } from '@/lib/todos'
import { $botRosterCanonicalRows, findBotRosterCanonicalFingerprint } from '@/store/bot-roster-canonical'
import { pendingSessionReplay } from '@/store/gateway'
import { $primaryGatewayRoute } from '@/store/gateway-primary-route'
import {
  isPrimaryRider,
  primaryConnectionForProfile,
  type PrimaryIdentity,
  primaryIdentity,
  sharedPrimaryRoute
} from '@/store/gateway-shared-route'
import {
  $changeEventsAvailable,
  $cronChangeTick,
  $projectsChangeTick,
  $sessionsChangeTick,
  projectsChangeNoticeForTick,
  projectsNoticeMatchesOwner,
  sessionsChangeNoticeForTick,
  sessionsNoticeMatchesOwner
} from '@/store/live-sync'
import { syncAllProfileAvatarsFromGateway } from '@/store/portal-agent-avatar-sync'
import { $onBattery, batteryPollInterval } from '@/store/power'
import {
  $activeGatewayProfile,
  $profileScope,
  ALL_PROFILES,
  normalizeProfileKey,
  refreshActiveProfile
} from '@/store/profile'
import { refreshProjects, refreshProjectTree } from '@/store/projects'
import {
  $activeSessionId,
  $busy,
  $connection,
  $currentCwd,
  $currentModelSource,
  $messagingSessions,
  $selectedStoredSessionId,
  $sessions,
  getSessionOwnerHint,
  getSessionOwnerHints,
  ownerLookupSessionRows,
  sessionMatchesStoredId,
  setCurrentCwd
} from '@/store/session'
import { $focusedStoredSessionId } from '@/store/session-focus'
import { matchesLiveSnapshot, ownsParkedReconnect, parkedReconnectOwners } from '@/store/session-live-source'
import {
  requestForSessionProfile,
  type SessionOwnerRoute,
  sessionOwnerRouteFromRow,
  type SessionOwnerScope
} from '@/store/session-request-router'
import { noteLiveSnapshot } from '@/store/session-runtime-owners'
import {
  $sessionStates,
  $sessionTiles,
  confirmReconnectSettlesExcept,
  matchesParkedReconnect,
  noteSessionEvent,
  type ParkedReconnect,
  parkedReconnects,
  runtimeSessionOwner,
  SESSION_WATCHDOG_TIMEOUT_MS,
  setLiveTurnBackend,
  setSessionStalled,
  writeSessionState
} from '@/store/session-states'
import { noteLiveSessionSource } from '@/store/session-unread'
import {
  clearActiveSessionTodos,
  clearSessionTodos,
  restoreSessionTodosFromHistory,
  setSessionTodos,
  todosForHydration
} from '@/store/todos'
import { createTranscriptTailRefresh } from '@/store/transcript-tail'

import type { ClientSessionState } from '../../types'
import { type DispatchedSessionRpcOwner, dispatchedSessionRpcOwner, sessionRpcOwner } from '../session-rpc-dispatcher'
import type { GatewayRequester } from '../types'

import { attachReturnAndSessionBackstop } from './background-sync-return'
import { useLiveWorkRoster } from './use-live-work-roster'
import { useScopedSessionsChangeSync } from './use-scoped-sessions-change-sync'

interface ActiveTranscriptSession {
  connectionId?: null | string
  ownerRoute?: SessionOwnerRoute
  profile?: string | null
}

export type ActiveTranscriptSessionResolution =
  | { session: ActiveTranscriptSession; status: 'resolved' }
  | { status: 'ambiguous' }
  | { status: 'none' }

/** Profile/connection scope used to read an active transcript from storage. */
export function profileScopeForTranscriptSession(stored: ActiveTranscriptSession | undefined): ProfileScope {
  if (!stored) {
    return undefined
  }

  if (stored.ownerRoute) {
    return {
      connectionId: stored.ownerRoute.connectionId,
      profile: stored.ownerRoute.targetProfile ?? stored.ownerRoute.profile
    }
  }

  if (stored.connectionId === null) {
    return {
      connectionId: null,
      profile: stored.profile ?? undefined
    }
  }

  return stored.profile
}

function activeConnectionIdNow(): string {
  const conn = $connection.get()

  return conn?.connectionId?.trim() || (conn?.mode === 'local' ? 'local' : '')
}

/** Dedupe key for one active transcript's last published page signature. */
function transcriptSignatureKey(
  stored: ActiveTranscriptSession,
  storedSessionId: string,
  foregroundConnectionId?: string
): string {
  if (stored.ownerRoute) {
    return JSON.stringify([
      stored.ownerRoute.connectionId,
      stored.ownerRoute.profile,
      stored.ownerRoute.targetProfile ?? '',
      stored.ownerRoute.mode ?? '',
      storedSessionId
    ])
  }

  if (stored.connectionId === null) {
    return JSON.stringify(['__legacy_primary__', stored.profile ?? 'default', storedSessionId])
  }

  if (foregroundConnectionId) {
    return JSON.stringify([foregroundConnectionId, stored.profile ?? 'default', storedSessionId])
  }

  return `${stored.profile ?? 'default'}:${storedSessionId}`
}

/**
 * Resolve the authoritative transcript owner for `(storedSessionId, runtimeSessionId)`
 * without arbitrarily picking the first colliding list row across gateways or
 * profiles. Returns `'ambiguous'` when multiple owners collide and no explicit
 * tile route, bound runtime owner, or unique scoped hint disambiguates them.
 */
export function resolveActiveTranscriptSessionState(
  storedSessionId: string,
  runtimeSessionId: string
): ActiveTranscriptSessionResolution {
  const verifiedOwner = $sessionTiles
    .get()
    .find(tile => tile.storedSessionId === storedSessionId && tile.runtimeId === runtimeSessionId)?.ownerRoute

  if (verifiedOwner) {
    return { session: { ownerRoute: verifiedOwner, profile: verifiedOwner.profile }, status: 'resolved' }
  }

  const connection = $connection.get()
  const primaryRoute = $primaryGatewayRoute.get()
  const activeConnectionId = connection?.connectionId?.trim() || (connection?.mode === 'local' ? 'local' : '')
  const primaryConnectionId =
    primaryRoute?.connectionId?.trim() ||
    (primaryRoute?.mode === 'local' ? 'local' : '') ||
    (!primaryRoute?.connectionId && !primaryRoute?.mode && connection?.mode === 'local' ? 'local' : '')

  // Bound runtime owner from `$sessionStates[runtimeSessionId]` (or inbound
  // runtime event ownership): prefer the runtime's own owner ahead of global
  // list rows so colliding rows from another gateway or profile never hijack
  // background sync or tool reads.
  const runtimeState = runtimeSessionId ? $sessionStates.get()[runtimeSessionId] : undefined
  const runtimeBoundOwner =
    runtimeState && runtimeState.storedSessionId === storedSessionId
      ? (runtimeState.owner ?? runtimeSessionOwner(runtimeSessionId))
      : !runtimeState && runtimeSessionId
        ? runtimeSessionOwner(runtimeSessionId)
        : undefined

  if (runtimeBoundOwner) {
    if (typeof runtimeBoundOwner === 'object' && runtimeBoundOwner.connectionId.trim()) {
      const enriched = enrichSessionOwnerRoute(storedSessionId, runtimeBoundOwner) ?? runtimeBoundOwner

      return { session: { ownerRoute: enriched, profile: enriched.profile }, status: 'resolved' }
    }

    if (typeof runtimeBoundOwner === 'string' && runtimeBoundOwner.trim()) {
      const boundProfile = runtimeBoundOwner.trim()

      if (primaryConnectionId) {
        const enriched =
          enrichSessionOwnerRoute(storedSessionId, { connectionId: primaryConnectionId, profile: boundProfile }) ?? {
            connectionId: primaryConnectionId,
            profile: boundProfile
          }

        return {
          session: {
            ownerRoute: enriched,
            profile: enriched.profile
          },
          status: 'resolved'
        }
      }

      return { session: { connectionId: null, profile: boundProfile }, status: 'resolved' }
    }
  }

  const allMatches = ownerLookupSessionRows().filter(session => sessionMatchesStoredId(session, storedSessionId))
  const exactMatches = allMatches.filter(session => session.id === storedSessionId)
  const preferredRows = exactMatches.length > 0 ? exactMatches : allMatches

  if (preferredRows.length > 0) {
    const primaryConnKey = primaryConnectionId || '__connectionless_primary__'
    const distinctConns = new Set(preferredRows.map(row => row.connection_id?.trim() || primaryConnKey))

    let scopedRows = preferredRows

    if (distinctConns.size > 1) {
      if (!connection) {
        return { status: 'ambiguous' }
      }

      scopedRows = preferredRows.filter(row => {
        const rowConn = row.connection_id?.trim()

        if (activeConnectionId) {
          return rowConn
            ? rowConn === activeConnectionId
            : Boolean(primaryConnectionId && primaryConnectionId === activeConnectionId)
        }

        return !rowConn
      })
    }

    if (scopedRows.length > 0) {
      const distinctProfiles = new Set(scopedRows.map(row => row.profile?.trim() || 'default'))

      if (distinctProfiles.size > 1) {
        const rowConns = new Set(scopedRows.map(row => row.connection_id?.trim() || primaryConnKey))

        if (rowConns.size === 1) {
          const onlyConn = [...rowConns][0]!

          if (onlyConn !== '__connectionless_primary__') {
            const connHints = getSessionOwnerHints(storedSessionId).filter(h => h.connectionId.trim() === onlyConn)

            if (connHints.length === 1) {
              return { session: { ownerRoute: connHints[0]!, profile: connHints[0]!.profile }, status: 'resolved' }
            }
          }
        }

        return { status: 'ambiguous' }
      }

      const matched = scopedRows[0]!
      const rowRoute = sessionOwnerRouteFromRow(matched)

      if (rowRoute) {
        return { session: { ownerRoute: rowRoute, profile: rowRoute.profile }, status: 'resolved' }
      }

      if (connection && !activeConnectionId) {
        return { session: { connectionId: null, profile: matched.profile }, status: 'resolved' }
      }

      return { session: { profile: matched.profile }, status: 'resolved' }
    }

    // Multiple colliding rows exist across other gateways and none match the
    // active connection: never fall through to `'none'` (where bare-ID owner
    // pin resolution would arbitrarily pick colliding row 0).
    if (distinctConns.size > 1) {
      if (activeConnectionId) {
        const connHints = getSessionOwnerHints(storedSessionId).filter(h => h.connectionId.trim() === activeConnectionId)

        if (connHints.length === 1) {
          return { session: { ownerRoute: connHints[0]!, profile: connHints[0]!.profile }, status: 'resolved' }
        }
      }

      return { status: 'ambiguous' }
    }
  }

  if (connection) {
    if (!activeConnectionId) {
      return { status: 'none' }
    }

    const connHints = getSessionOwnerHints(storedSessionId).filter(h => h.connectionId.trim() === activeConnectionId)

    if (connHints.length === 1) {
      return { session: { ownerRoute: connHints[0]!, profile: connHints[0]!.profile }, status: 'resolved' }
    }

    if (connHints.length > 1) {
      return { status: 'ambiguous' }
    }

    return { status: 'none' }
  }

  const allHints = getSessionOwnerHints(storedSessionId)

  if (allHints.length > 1) {
    return { status: 'ambiguous' }
  }

  const ownerRoute = getSessionOwnerHint(storedSessionId)

  return ownerRoute ? { session: { ownerRoute, profile: ownerRoute.profile }, status: 'resolved' } : { status: 'none' }
}

/** Only a runtime-matched explicit tile owner or bound runtime owner overrides visible rows; colliding rows refuse rather than guessing. */
export function resolveActiveTranscriptSession(
  storedSessionId: string,
  runtimeSessionId: string
): ActiveTranscriptSession | undefined {
  const resolved = resolveActiveTranscriptSessionState(storedSessionId, runtimeSessionId)

  return resolved.status === 'resolved' ? resolved.session : undefined
}

export interface ActiveTranscriptRefreshDeps {
  activeSessionIdRef: MutableRefObject<string | null>
  busyRef: MutableRefObject<boolean>
  requestSequenceRef: MutableRefObject<number>
  selectedStoredSessionIdRef: MutableRefObject<string | null>
  resolveSession: (storedSessionId: string, runtimeSessionId: string) => ActiveTranscriptSession | null | undefined
  signatureRef: MutableRefObject<Map<string, string>>
  updateSessionState: (
    sessionId: string,
    updater: (state: ClientSessionState) => ClientSessionState,
    storedSessionId?: string | null
  ) => ClientSessionState
}

/**
 * Stop idles the view at the click, but the stopped turn's rows stay unstored
 * until its interrupted `message.complete` binds the receipt. A page read in
 * that gap already holds the stored turn, so the merge drew it twice until the
 * completion landed (#144899 N2). The hold ends with the binding, or with the
 * Stop cooldown when no receipt ever comes.
 */
export function stopAwaitsItsReceipt(state: ClientSessionState, runtimeId: string): boolean {
  if (!state.interrupted || !isSessionRecentlyInterrupted(runtimeId)) {
    return false
  }

  const messages = state.messages
  const lastUser = messages.findLastIndex(message => message.role === 'user')
  const lastReply = messages.findLastIndex(message => message.role === 'assistant' && !message.hidden)

  if (lastReply > lastUser) {
    return !messages[lastReply].persistedTurn
  }

  return lastUser >= 0 && messages[lastUser].rowId === undefined
}

function tileRuntimeOwnsLiveState(runtimeId: string): boolean {
  const state = $sessionStates.get()[runtimeId]

  return Boolean(
    state &&
      (state.busy || state.awaitingResponse || state.needsInput || state.turnLive || stopAwaitsItsReceipt(state, runtimeId))
  )
}

/** Backfill/retention may prepend or release a prefix without changing the tail. */
function transcriptChangedDuringRead(before: ChatMessage[] | undefined, after: ChatMessage[] | undefined): boolean {
  if (before === after) {
    return false
  }

  if (!before?.length || !after?.length) {
    return true
  }

  // Require the entire shorter transcript to be an unchanged suffix. Matching
  // only the last row would miss edits/tool updates earlier in the current turn.
  const overlap = Math.min(before.length, after.length)

  for (let offset = 1; offset <= overlap; offset += 1) {
    if (before[before.length - offset] !== after[after.length - offset]) {
      return true
    }
  }

  return false
}

/** Zero persisted rows read over a populated runtime bound to the SAME stored
 *  session. An empty page is not proof the transcript is empty — it is also
 *  what a respawning backend (or a state.db read racing the change event)
 *  returns. A runtime rebound to another stored id while the read was in
 *  flight holds no evidence about the requested transcript. */
function emptyPageOverPopulatedTranscript(
  page: readonly unknown[],
  current: ClientSessionState | undefined,
  storedSessionId: string
): boolean {
  return page.length === 0 && Boolean(current?.messages.length) && current?.storedSessionId === storedSessionId
}

type TileTranscriptTarget = {
  ownerProfile?: string
  ownerRoute?: SessionOwnerRoute
  storedSessionId: string
  runtimeId?: string
}

/** Resolve the authoritative owner for a workspace tile before any passive
 *  transcript read or fingerprint lookup. Explicit `tile.ownerRoute` wins,
 *  followed by the tile runtime's bound owner (`$sessionStates[runtimeId].owner`
 *  or inbound `runtimeSessionOwner`), then `tile.ownerProfile`, then the
 *  ambiguity-aware list/hint resolver. Ambiguous collisions return
 *  `{ status: 'ambiguous' }` so passive sync defers instead of reading a
 *  colliding bot's transcript. */
export function resolveTileTranscriptOwner(tile: TileTranscriptTarget): ActiveTranscriptSessionResolution {
  const storedSessionId = tile.storedSessionId

  if (!storedSessionId) {
    return { status: 'none' }
  }

  if (tile.ownerRoute?.connectionId.trim()) {
    const enriched = enrichSessionOwnerRoute(storedSessionId, tile.ownerRoute) ?? tile.ownerRoute

    return { session: { ownerRoute: enriched, profile: enriched.profile }, status: 'resolved' }
  }

  const connection = $connection.get()
  const primaryRoute = $primaryGatewayRoute.get()
  const primaryConnectionId =
    primaryRoute?.connectionId?.trim() ||
    (primaryRoute?.mode === 'local' ? 'local' : '') ||
    (!primaryRoute?.connectionId && !primaryRoute?.mode && connection?.mode === 'local' ? 'local' : '')

  const runtimeSessionId = tile.runtimeId
  const runtimeState = runtimeSessionId ? $sessionStates.get()[runtimeSessionId] : undefined
  const runtimeBoundOwner =
    runtimeState && runtimeState.storedSessionId === storedSessionId
      ? (runtimeState.owner ?? runtimeSessionOwner(runtimeSessionId))
      : !runtimeState && runtimeSessionId
        ? runtimeSessionOwner(runtimeSessionId)
        : undefined

  if (runtimeBoundOwner) {
    if (typeof runtimeBoundOwner === 'object' && runtimeBoundOwner.connectionId.trim()) {
      const enriched = enrichSessionOwnerRoute(storedSessionId, runtimeBoundOwner) ?? runtimeBoundOwner

      return { session: { ownerRoute: enriched, profile: enriched.profile }, status: 'resolved' }
    }

    if (typeof runtimeBoundOwner === 'string' && runtimeBoundOwner.trim()) {
      const boundProfile = runtimeBoundOwner.trim()

      if (primaryConnectionId) {
        const enriched =
          enrichSessionOwnerRoute(storedSessionId, { connectionId: primaryConnectionId, profile: boundProfile }) ?? {
            connectionId: primaryConnectionId,
            profile: boundProfile
          }

        return { session: { ownerRoute: enriched, profile: enriched.profile }, status: 'resolved' }
      }

      return { session: { connectionId: null, profile: boundProfile }, status: 'resolved' }
    }
  }

  const explicitProfile = tile.ownerProfile?.trim()

  if (explicitProfile) {
    if (primaryConnectionId) {
      const enriched =
        enrichSessionOwnerRoute(storedSessionId, { connectionId: primaryConnectionId, profile: explicitProfile }) ?? {
          connectionId: primaryConnectionId,
          profile: explicitProfile
        }

      return { session: { ownerRoute: enriched, profile: enriched.profile }, status: 'resolved' }
    }

    return { session: { connectionId: null, profile: explicitProfile }, status: 'resolved' }
  }

  return resolveActiveTranscriptSessionState(storedSessionId, runtimeSessionId ?? '')
}

function resolvedTileSessionForKeys(
  tile: TileTranscriptTarget,
  resolvedSession?: ActiveTranscriptSession
): ActiveTranscriptSession | undefined {
  if (resolvedSession !== undefined) {
    return resolvedSession
  }

  const resolved = resolveTileTranscriptOwner(tile)

  return resolved.status === 'resolved' ? resolved.session : undefined
}

/** Signature key per tile — carries the resolved owner route so two
 *  connections/profiles sharing a stored id (or a tile re-homed to another
 *  owner, even when `tile.ownerRoute` is absent) never alias. */
function tileTranscriptSignatureKey(
  tile: TileTranscriptTarget,
  resolvedSession?: ActiveTranscriptSession
): string {
  const effective = resolvedTileSessionForKeys(tile, resolvedSession)
  const route = effective?.ownerRoute ?? tile.ownerRoute

  if (route) {
    return `tile:${route.connectionId}:${route.targetProfile ?? route.profile}:${tile.storedSessionId}`
  }

  if (effective?.connectionId === null) {
    return `tile:__legacy_primary__:${normalizeProfileKey(effective.profile)}:${tile.storedSessionId}`
  }

  if (effective?.profile?.trim()) {
    return `tile:__profile__:${normalizeProfileKey(effective.profile)}:${tile.storedSessionId}`
  }

  return `tile:${tile.storedSessionId}`
}

/** Owner-scoped row fingerprint key for the pre-fetch gate (#95767).
 *  Scoped strictly by `(connectionId, targetProfile, storedId)` so two tiles
 *  with the same stored id on different connections never collide. */
function tileRowFingerprintKey(
  tile: TileTranscriptTarget,
  resolvedSession?: ActiveTranscriptSession
): string {
  const effective = resolvedTileSessionForKeys(tile, resolvedSession)
  const route = effective?.ownerRoute ?? tile.ownerRoute

  if (route) {
    const conn = route.connectionId.trim()
    const profile = normalizeProfileKey(route.targetProfile ?? route.profile)

    return `tile-meta:${conn}:${profile}:${tile.storedSessionId}`
  }

  if (effective?.connectionId === null) {
    return `tile-meta:__legacy_primary__:${normalizeProfileKey(effective.profile)}:${tile.storedSessionId}`
  }

  if (effective?.profile?.trim()) {
    return `tile-meta:__profile__:${normalizeProfileKey(effective.profile)}:${tile.storedSessionId}`
  }

  return `tile-meta:${tile.storedSessionId}`
}

/** The session row backing a tile, if it is listed in the sidebar slices and
 *  matches the tile's resolved owner. Listed slices only, never
 *  ownerLookupSessionRows(): its owner-only stubs include parked hidden rows
 *  no list page refreshes, so their fingerprint would freeze the tile. Hidden
 *  Bot Chat tiles get their live fingerprint from the polled bot roster's
 *  `canonical_session` mirror instead. */
function tileListRow(storedSessionId: string, owner?: ActiveTranscriptSession) {
  const candidates = [
    ...$sessions.get().filter(session => sessionMatchesStoredId(session, storedSessionId)),
    ...$messagingSessions.get().filter(session => sessionMatchesStoredId(session, storedSessionId))
  ]

  if (candidates.length === 0) {
    return undefined
  }

  const primaryRoute = $primaryGatewayRoute.get()
  const connection = $connection.get()
  const primaryConnectionId =
    primaryRoute?.connectionId?.trim() ||
    (primaryRoute?.mode === 'local' ? 'local' : '') ||
    (!primaryRoute?.connectionId && !primaryRoute?.mode && connection?.mode === 'local' ? 'local' : '')

  if (owner?.ownerRoute) {
    const targetConn = owner.ownerRoute.connectionId.trim()
    const allowedProfiles = new Set(
      [owner.ownerRoute.profile, owner.ownerRoute.targetProfile]
        .filter((value): value is string => Boolean(value?.trim()))
        .map(normalizeProfileKey)
    )

    return candidates.find(row => {
      const rowConn = row.connection_id?.trim() || primaryConnectionId
      const rowProfile = normalizeProfileKey(row.profile)

      return rowConn === targetConn && (allowedProfiles.size === 0 || allowedProfiles.has(rowProfile))
    })
  }

  if (owner?.connectionId === null) {
    const targetProfile = normalizeProfileKey(owner.profile)

    return candidates.find(row => !row.connection_id?.trim() && normalizeProfileKey(row.profile) === targetProfile)
  }

  if (owner?.profile?.trim()) {
    const targetProfile = normalizeProfileKey(owner.profile)
    const matching = candidates.filter(row => normalizeProfileKey(row.profile) === targetProfile)
    const distinctConns = new Set(matching.map(row => row.connection_id?.trim() || primaryConnectionId))

    return distinctConns.size === 1 ? matching[0] : undefined
  }

  const distinctOwners = new Set(
    candidates.map(row => `${row.connection_id?.trim() || primaryConnectionId}\0${normalizeProfileKey(row.profile)}`)
  )

  return distinctOwners.size === 1 ? candidates[0] : undefined
}

/**
 * Reconcile the persisted transcripts of every open WORKSPACE TILE (#93942
 * slice 1). Bot canonical chats live here — never in $sessions /
 * $messagingSessions (they carry the core `hidden` flag), so the main-pane
 * reconcile path's resolveSession() bails on them and a background delivery
 * never reaches an open bot chat. Each tile carries its own stored↔runtime id
 * pair, so no resolution step is needed; refreshes are signature-gated per
 * tile so a no-change event costs nothing, and a busy tile is skipped (its own
 * stream owns the view while streaming).
 *
 * Sequencing note (#94255 review): all tiles SHARE one request sequence, so a
 * second tick arriving mid-read invalidates every in-flight read from the
 * first (latest-wins — same discipline as the main pane path). Under rapid
 * tick bursts only the final tick lands updates; that is intended, since each
 * tick re-reads from storage anyway.
 */
function pruneClosedTileSignatures(
  signatureRef: MutableRefObject<Map<string, string>>,
  tiles: readonly TileTranscriptTarget[]
): void {
  const openSignatureKeys = new Set(tiles.map(tile => tileTranscriptSignatureKey(tile)))
  // The pre-fetch row fingerprints (#95767) live in the same map under
  // `tile-meta:` keys — they track open tiles the same way, so a closed tile
  // prunes both and the map never grows one entry per ever-opened tile.
  const openFingerprintKeys = new Set(tiles.map(tile => tileRowFingerprintKey(tile)))

  for (const signatureKey of signatureRef.current.keys()) {
    if (!openSignatureKeys.has(signatureKey) && !openFingerprintKeys.has(signatureKey)) {
      signatureRef.current.delete(signatureKey)
    }
  }
}

function pruneClosedTileRequestSequences(
  tileRequestSequencesRef: MutableRefObject<Map<string, number>> | undefined,
  tiles: readonly TileTranscriptTarget[]
): void {
  if (!tileRequestSequencesRef) {
    return
  }

  const openKeys = new Set(tiles.map(tile => tileTranscriptSignatureKey(tile)))

  for (const key of tileRequestSequencesRef.current.keys()) {
    if (!openKeys.has(key)) {
      tileRequestSequencesRef.current.delete(key)
    }
  }
}

function beginTileTranscriptRequest(
  signatureKey: string,
  requestSequenceRef: MutableRefObject<number>,
  tileRequestSequencesRef: MutableRefObject<Map<string, number>> | undefined
): () => boolean {
  if (!tileRequestSequencesRef) {
    const requestId = ++requestSequenceRef.current

    return () => requestId !== requestSequenceRef.current
  }

  const requestId = (tileRequestSequencesRef.current.get(signatureKey) ?? 0) + 1
  tileRequestSequencesRef.current.set(signatureKey, requestId)

  return () => tileRequestSequencesRef.current.get(signatureKey) !== requestId
}

function findLiveTile(
  storedSessionId: string,
  runtimeSessionId: string,
  tilesOverride: TileTranscriptTarget[] | undefined,
  preserveOtherSignatures: boolean
): TileTranscriptTarget | undefined {
  // Scoped production passes (`preserveOtherSignatures: true`) pass a filtered
  // subset of tiles to request, so liveness MUST check the live `$sessionTiles`
  // store; only direct unit tests with a synthetic `tilesOverride` check the override.
  const source = tilesOverride && !preserveOtherSignatures ? tilesOverride : $sessionTiles.get()

  return source.find(t => t.storedSessionId === storedSessionId && t.runtimeId === runtimeSessionId)
}

export async function reconcileTileTranscripts({
  bypassRosterFingerprintGate = false,
  preserveOtherSignatures = false,
  requestSequenceRef,
  signatureRef,
  tileRequestSequencesRef,
  updateSessionState,
  tiles: tilesOverride
}: {
  /** Authoritative `sessions.changed` events must never be suppressed by a
   *  cached 5s-polled bot roster fingerprint whose poll hasn't landed yet. */
  bypassRosterFingerprintGate?: boolean
  preserveOtherSignatures?: boolean
  requestSequenceRef: MutableRefObject<number>
  signatureRef: MutableRefObject<Map<string, string>>
  /** Per-tile request sequence map so a scoped refresh for one tile never
   *  cancels an in-flight transcript read for a different tile. */
  tileRequestSequencesRef?: MutableRefObject<Map<string, number>>
  tiles?: TileTranscriptTarget[]
  updateSessionState: (
    sessionId: string,
    updater: (state: ClientSessionState) => ClientSessionState,
    storedSessionId?: string | null
  ) => ClientSessionState
}): Promise<void> {
  const tiles = tilesOverride ?? $sessionTiles.get()

  if (!preserveOtherSignatures) {
    pruneClosedTileSignatures(signatureRef, tiles)
    pruneClosedTileRequestSequences(tileRequestSequencesRef, tiles)
  }

  for (const tile of tiles) {
    const storedSessionId = tile.storedSessionId
    const runtimeSessionId = tile.runtimeId

    if (!runtimeSessionId) {
      // Resume not yet bound — the tile's own stream owns the view.
      continue
    }

    if (!storedSessionId || !runtimeSessionId || tileRuntimeOwnsLiveState(runtimeSessionId)) {
      continue
    }

    if ($activeSessionId.get() === runtimeSessionId) {
      // The main pane reconcile already owns this surface.
      continue
    }

    const liveTileNow = () =>
      findLiveTile(storedSessionId, runtimeSessionId, tilesOverride, preserveOtherSignatures)

    // Resolve the tile's authoritative owner (explicit `tile.ownerRoute`, else
    // bound runtime owner, else `tile.ownerProfile`, else unambiguous list/hint
    // owner). Defer completely when ownership is ambiguous so passive sync
    // never reads or overwrites a colliding bot's transcript.
    const ownerResolution = resolveTileTranscriptOwner(tile)

    if (ownerResolution.status === 'ambiguous') {
      continue
    }

    const resolvedSession = ownerResolution.status === 'resolved' ? ownerResolution.session : undefined
    const profileScope = profileScopeForTranscriptSession(resolvedSession)
    const signatureKey = tileTranscriptSignatureKey(tile, resolvedSession)
    const activeConnNow = () => {
      const conn = $connection.get()

      return conn?.connectionId?.trim() || (conn?.mode === 'local' ? 'local' : '')
    }
    const activeProfileNow = () => normalizeProfileKey($activeGatewayProfile.get())
    const startForegroundConn = activeConnNow()
    const startForegroundProfile = activeProfileNow()
    const ownerStillConfirmed = () => {
      const liveTile = liveTileNow()

      if (!liveTile) {
        return false
      }

      const currentState = $sessionStates.get()[runtimeSessionId]

      if (currentState?.storedSessionId && currentState.storedSessionId !== storedSessionId) {
        return false
      }

      const liveResolution = resolveTileTranscriptOwner(liveTile)

      if (liveResolution.status === 'ambiguous') {
        return false
      }

      if (ownerResolution.status === 'resolved') {
        return (
          liveResolution.status === 'resolved' &&
          tileTranscriptSignatureKey(liveTile, liveResolution.session) === signatureKey
        )
      }

      // Unscoped tile started on the unambiguous foreground `(startForegroundConn,
      // startForegroundProfile)`: allow a sidebar delta (`getSession`) that
      // materializes the SAME foreground owner mid-flight, but reject any
      // foreground switch or resolution onto a different owner.
      const currentForegroundConn = activeConnNow()
      const currentForegroundProfile = activeProfileNow()

      if (currentForegroundConn !== startForegroundConn || currentForegroundProfile !== startForegroundProfile) {
        return false
      }

      if (liveResolution.status === 'none') {
        return true
      }

      const liveSession = liveResolution.session
      const liveConn = liveSession.ownerRoute?.connectionId?.trim()
      const liveProfile = normalizeProfileKey(
        liveSession.ownerRoute?.targetProfile ?? liveSession.ownerRoute?.profile ?? liveSession.profile
      )
      const connMatches =
        liveSession.connectionId === null
          ? !startForegroundConn
          : !liveConn || liveConn === startForegroundConn
      const profileMatches = !liveProfile || liveProfile === startForegroundProfile

      return connMatches && profileMatches
    }

    // Pre-fetch gate (#95767): when the session's sidebar row (or, for hidden
    // Bot Chat tiles on non-authoritative ticks, the live polled bot roster's
    // `canonical_session` row) has an unchanged owner-scoped fingerprint, skip
    // the 120-row transcript fetch. Authoritative `sessions.changed` refreshes
    // (`bypassRosterFingerprintGate: true`) NEVER let a cached roster poll
    // suppress a hidden tile refresh, and tiles explicitly named in a scoped
    // change notice (`preserveOtherSignatures`) bypass the gate so a concurrent
    // delta row patch cannot mask a known transcript update.
    const listRow = tileListRow(storedSessionId, resolvedSession)
    const rosterTile = resolvedSession?.ownerRoute ? { ...tile, ownerRoute: resolvedSession.ownerRoute } : tile
    const rosterFingerprint = listRow ? null : findBotRosterCanonicalFingerprint(rosterTile)
    const rowFingerprint = listRow ? sessionListFingerprint(listRow) : rosterFingerprint
    const rowFingerprintKey = tileRowFingerprintKey(tile, resolvedSession)
    const allowPreFetchSkip = !preserveOtherSignatures && (Boolean(listRow) || !bypassRosterFingerprintGate)

    if (
      allowPreFetchSkip &&
      rowFingerprint !== null &&
      signatureRef.current.get(rowFingerprintKey) === rowFingerprint
    ) {
      continue
    }

    const requestSuperseded = beginTileTranscriptRequest(signatureKey, requestSequenceRef, tileRequestSequencesRef)

    try {
      const replay = pendingSessionReplay(runtimeSessionId)

      if (replay && !(await replay)) {
        continue
      }

      if (requestSuperseded() || !ownerStillConfirmed() || tileRuntimeOwnsLiveState(runtimeSessionId)) {
        continue
      }

      const messagesAtRequest = $sessionStates.get()[runtimeSessionId]?.messages

      // A freshly minted draft tile has no state.db row until the first prompt
      // persists it (#123622) — reading its transcript before anything was ever
      // sent only ever 404s.
      if (!messagesAtRequest?.length && sessionCreatedThisRun(storedSessionId)) {
        continue
      }

      // Passive: a hidden tile's refresh must never cold-start its owner
      // backend or hold a pool slot (#103375); no warm backend = retry next tick.
      // Owner resolution already ran above (including explicit routes, legacy
      // primary, untagged rows, and unambiguous foreground `none`): never let
      // client.ts bare-ID pin lookup redirect the fetch to a colliding hint.
      const tailRefresh = createTranscriptTailRefresh()
      try {
        const latest = await getLatestSessionMessages(storedSessionId, profileScope, {
          passive: true,
          skipOwnerPin: true,
          tailCapture: tailRefresh.sink
        })
        const replayAtReturn = pendingSessionReplay(runtimeSessionId)

        if (replayAtReturn && !(await replayAtReturn)) {
          continue
        }

        // Re-checked after every await: reads the fresh store each time.
        const stale = () =>
          requestSuperseded() ||
          tileRuntimeOwnsLiveState(runtimeSessionId) ||
          transcriptChangedDuringRead(messagesAtRequest, $sessionStates.get()[runtimeSessionId]?.messages) ||
          !ownerStillConfirmed()

        const current = $sessionStates.get()[runtimeSessionId]

        if (stale()) {
          // Tile closed or superseded mid-read — discard AND prune its
          // signature so the map doesn't grow one entry per ever-opened tile
          // for the app's lifetime (#94255 review point 3).
          signatureRef.current.delete(signatureKey)

          continue
        }

        // Same rule as the active pane below: a transient zero-row page must not
        // blank a populated tile, and leaves no signature behind.
        if (emptyPageOverPopulatedTranscript(latest.messages, current, storedSessionId)) {
          continue
        }

        const signature = sessionMessagesSignature(latest.messages)

        if (signatureRef.current.get(signatureKey) === signature) {
          // Restore any LRU-evicted paging entry without overwriting an active
          // backfill or retention-rewind boundary.
          tailRefresh.seedIfMissing()

          // Transcript already in sync — arm the pre-fetch gate so the next
          // no-change tick skips the fetch entirely (#95767).
          if (rowFingerprint !== null) {
            signatureRef.current.set(rowFingerprintKey, rowFingerprint)
          }

          continue
        }

        const messages = await extendRefreshPageToOverlap(
          toChatMessages(latest.messages),
          current?.messages ?? [],
          olderPageReader(storedSessionId, profileScope, latest, { skipOwnerPin: true })
        )

        if (stale()) {
          signatureRef.current.delete(signatureKey)

          continue
        }

        signatureRef.current.set(signatureKey, signature)

        // Remember the row fingerprint that produced this transcript, so the
        // next tick's pre-fetch gate can skip the fetch while the row is
        // unchanged (#95767).
        if (rowFingerprint !== null) {
          signatureRef.current.set(rowFingerprintKey, rowFingerprint)
        }

        let graftedMessages: ChatMessage[] | undefined
        updateSessionState(
          runtimeSessionId,
          state => {
            graftedMessages = graftRefreshedTailOntoBackfill(messages, state.messages)

            return {
              ...state,
              // An un-acked optimistic `user-*` row exists only here, so a
              // background refresh that lands mid-send would drop it and the
              // message would have to be retyped. Same composition order as
              // reconcileAuthoritativeChatMessages (use-session-actions/index.ts).
              // Trailing client-local system notices (fallback switch, #126422)
              // are re-grafted last: the stored page cannot carry them.
              messages: preserveLocalSystemNotices(
                preserveLocalAssistantErrors(
                  preserveLocalPendingTurnMessages(graftedMessages, state.messages),
                  state.messages
                ),
                state.messages
              )
            }
          },
          storedSessionId
        )
        tailRefresh.commit(messagesAtRequest, graftedMessages)
      } finally {
        tailRefresh.cancel()
      }
    } catch {
      // Non-fatal: the next change event retries.
    }
  }
}

export type TranscriptHydrationTarget =
  | { status: 'ambiguous' }
  | {
      isOwnerStillConfirmed: () => boolean
      skipOwnerPin: boolean
      status: 'ready'
      storedProfile: ProfileScope
    }

/**
 * Resolve the authoritative owner and mid-flight confirmation guard for a
 * stored transcript hydration (`wiring.tsx` post-turn fallback, live-turn
 * silence catch-up, peer sync). Returns `'ambiguous'` when multiple owners
 * collide so callers defer instead of collapsing ambiguity to `undefined`.
 */
export function resolveTranscriptHydrationTarget(
  storedSessionId: string,
  runtimeSessionId: string
): TranscriptHydrationTarget {
  const resolveCurrent = () => {
    const matchingTile = $sessionTiles
      .get()
      .find(tile => tile.runtimeId === runtimeSessionId && tile.storedSessionId === storedSessionId)

    return matchingTile
      ? resolveTileTranscriptOwner(matchingTile)
      : resolveActiveTranscriptSessionState(storedSessionId, runtimeSessionId)
  }

  const resolved = resolveCurrent()

  if (resolved.status === 'ambiguous') {
    return { status: 'ambiguous' }
  }

  const resolvedSession = resolved.status === 'resolved' ? resolved.session : undefined
  const startForegroundConn = activeConnectionIdNow()
  const startForegroundProfile = normalizeProfileKey($activeGatewayProfile.get())
  const initialKey = tileTranscriptSignatureKey({ storedSessionId }, resolvedSession)

  return {
    isOwnerStillConfirmed: () => {
      const currentState = $sessionStates.get()[runtimeSessionId]

      if (currentState?.storedSessionId && currentState.storedSessionId !== storedSessionId) {
        return false
      }

      const live = resolveCurrent()

      if (live.status === 'ambiguous') {
        return false
      }

      if (resolved.status === 'resolved') {
        if (live.status !== 'resolved') {
          return false
        }

        if (
          resolvedSession &&
          !resolvedSession.ownerRoute &&
          resolvedSession.connectionId !== null &&
          activeConnectionIdNow() !== startForegroundConn
        ) {
          return false
        }

        return tileTranscriptSignatureKey({ storedSessionId }, live.session) === initialKey
      }

      const currentForegroundConn = activeConnectionIdNow()
      const currentForegroundProfile = normalizeProfileKey($activeGatewayProfile.get())

      if (currentForegroundConn !== startForegroundConn || currentForegroundProfile !== startForegroundProfile) {
        return false
      }

      if (live.status === 'none') {
        return true
      }

      const liveSession = live.session
      const liveConn = liveSession.ownerRoute?.connectionId?.trim()
      const liveProfile = normalizeProfileKey(
        liveSession.ownerRoute?.targetProfile ?? liveSession.ownerRoute?.profile ?? liveSession.profile
      )
      const connMatches =
        liveSession.connectionId === null
          ? !startForegroundConn
          : !liveConn || liveConn === startForegroundConn
      const profileMatches = !liveProfile || liveProfile === startForegroundProfile

      return connMatches && profileMatches
    },
    skipOwnerPin: true,
    status: 'ready',
    storedProfile: profileScopeForTranscriptSession(resolvedSession)
  }
}

/** Best-effort post-turn fallback when the live stream did not carry an answer. */
export async function hydrateStoredSessionTranscript({
  attempts,
  cachedMessages,
  isOwnerStillConfirmed,
  skipOwnerPin = false,
  storedSessionId,
  runtimeSessionId,
  storedProfile,
  updateSessionState
}: {
  attempts: number
  /** The chat's rows in the wiring cache. `$sessionStates` keeps none for a chat off screen (each publish
   *  releases them as a new empty list), which would read as "changed during the read" and drop the refresh. */
  cachedMessages?: () => ChatMessage[] | undefined
  isOwnerStillConfirmed?: () => boolean
  skipOwnerPin?: boolean
  storedSessionId: string
  runtimeSessionId: string
  storedProfile: ProfileScope
  updateSessionState: ActiveTranscriptRefreshDeps['updateSessionState']
}): Promise<void> {
  // Defense in depth: an unscoped caller that passed `storedProfile: undefined`
  // must still defer whenever ownership of `(storedSessionId, runtimeSessionId)`
  // is ambiguous across colliding gateways or profiles.
  const isUnscopedAmbiguous = () => {
    if (storedProfile !== undefined) {
      return false
    }

    const matchingTile = $sessionTiles
      .get()
      .find(tile => tile.runtimeId === runtimeSessionId && tile.storedSessionId === storedSessionId)
    const resolution = matchingTile
      ? resolveTileTranscriptOwner(matchingTile)
      : resolveActiveTranscriptSessionState(storedSessionId, runtimeSessionId)

    return resolution.status === 'ambiguous'
  }

  if (isUnscopedAmbiguous()) {
    return
  }

  const replay = pendingSessionReplay(runtimeSessionId)

  if (replay && !(await replay)) {
    return
  }

  const currentMessages = () => cachedMessages?.() ?? $sessionStates.get()[runtimeSessionId]?.messages
  const messagesAtRequest = currentMessages()

  const superseded = () =>
    tileRuntimeOwnsLiveState(runtimeSessionId) ||
    transcriptChangedDuringRead(messagesAtRequest, currentMessages()) ||
    (isOwnerStillConfirmed !== undefined && !isOwnerStillConfirmed()) ||
    isUnscopedAmbiguous()

  for (let index = 0; index < Math.max(1, attempts); index += 1) {
    if (index > 0) {
      await new Promise(resolve => window.setTimeout(resolve, 250))
    }

    if (superseded()) {
      return
    }

    const tailRefresh = createTranscriptTailRefresh()
    try {
      const latest = await getLatestSessionMessages(storedSessionId, storedProfile, {
        ...(skipOwnerPin ? { skipOwnerPin: true } : {}),
        tailCapture: tailRefresh.sink
      })
      const replayAtReturn = pendingSessionReplay(runtimeSessionId)

      if (replayAtReturn && !(await replayAtReturn)) {
        return
      }

      // This fallback belongs to the completed turn, not any subsequent turn
      // that ran during the read or retry delay. Its todo restore is stale too.
      if (superseded()) {
        return
      }

      // A zero-row page over the populated turn is a transient read, not the
      // answer.
      const current = $sessionStates.get()[runtimeSessionId]

      if (
        emptyPageOverPopulatedTranscript(
          latest.messages,
          current && { ...current, messages: currentMessages() ?? [] },
          storedSessionId
        )
      ) {
        continue
      }

      const messages = await extendRefreshPageToOverlap(
        toChatMessages(latest.messages),
        currentMessages() ?? [],
        olderPageReader(storedSessionId, storedProfile, latest, skipOwnerPin ? { skipOwnerPin: true } : undefined)
      )

      if (superseded()) {
        return
      }

      let graftedMessages: ChatMessage[] | undefined
      updateSessionState(
        runtimeSessionId,
        state => {
          graftedMessages = graftRefreshedTailOntoBackfill(messages, state.messages)

          return {
            ...state,
            // Keep backfilled pages, un-acked optimistic input, local errors, and
            // trailing client-local system notices (#126422).
            messages: preserveLocalSystemNotices(
              preserveLocalAssistantErrors(
                preserveLocalPendingTurnMessages(graftedMessages, state.messages),
                state.messages
              ),
              state.messages
            )
          }
        },
        storedSessionId
      )
      tailRefresh.commit(messagesAtRequest, graftedMessages)

      // Deferred resume can supply its first confirmed result here. Never
      // apply it again as an unversioned update that bypasses revision checks.
      if (restoreSessionTodosFromHistory(runtimeSessionId, messages)) {
        return
      }

      const latestTodos = latestSessionTodos(messages)
      const restored = todosForHydration(latestTodos)

      if (latestTodos?.length === 0) {
        // An explicit empty result retires the list; missing paged history does not.
        clearSessionTodos(runtimeSessionId)
      } else if (restored) {
        setSessionTodos(runtimeSessionId, restored)
      } else {
        clearActiveSessionTodos(runtimeSessionId)
      }

      return
    } catch {
      // Best-effort fallback when live stream payloads are empty.
    } finally {
      tailRefresh.cancel()
    }
  }
}

/** Reconcile one persisted transcript snapshot into the currently viewed session. */
export async function reconcileActiveTranscript({
  activeSessionIdRef,
  busyRef,
  requestSequenceRef,
  resolveSession,
  selectedStoredSessionIdRef,
  signatureRef,
  updateSessionState
}: ActiveTranscriptRefreshDeps): Promise<void> {
  const storedSessionId = selectedStoredSessionIdRef.current
  const runtimeSessionId = activeSessionIdRef.current

  // The two refs move separately on a switch (resumeSession names the new
  // stored id before the active runtime changes). A runtime already hosting a
  // different stored session is mid-switch: writing under the selected id
  // would re-key it, and its next session.info would read as a compression
  // rotation that drags the route back.
  const hostsOtherSession = () => {
    const hosted = runtimeSessionId ? $sessionStates.get()[runtimeSessionId]?.storedSessionId : null

    return Boolean(hosted && hosted !== storedSessionId)
  }

  if (
    !storedSessionId ||
    !runtimeSessionId ||
    busyRef.current ||
    tileRuntimeOwnsLiveState(runtimeSessionId) ||
    hostsOtherSession()
  ) {
    return
  }

  const stored = resolveSession(storedSessionId, runtimeSessionId)

  if (!stored) {
    return
  }

  const requestId = requestSequenceRef.current + 1
  requestSequenceRef.current = requestId
  const replay = pendingSessionReplay(runtimeSessionId)

  if (replay && !(await replay)) {
    return
  }

  if (
    requestId !== requestSequenceRef.current ||
    busyRef.current ||
    tileRuntimeOwnsLiveState(runtimeSessionId) ||
    selectedStoredSessionIdRef.current !== storedSessionId ||
    activeSessionIdRef.current !== runtimeSessionId
  ) {
    return
  }

  // Busy at both endpoints can be false even though an entire turn streamed
  // while HTTP was in flight. Never let that older read replace newer text.
  const messagesAtRequest = $sessionStates.get()[runtimeSessionId]?.messages

  // A freshly minted draft has no state.db row until the first prompt persists it
  // (#123622) — reading its transcript before anything was ever sent only ever
  // 404s, since an empty local view already IS the correct (empty) render.
  if (!messagesAtRequest?.length && sessionCreatedThisRun(storedSessionId)) {
    return
  }

  const startForegroundConn = activeConnectionIdNow()
  const profileScope: ProfileScope = profileScopeForTranscriptSession(stored)
  const signatureKey = transcriptSignatureKey(stored, storedSessionId, startForegroundConn)
  // `resolveSession` already selected the authoritative owner (or active
  // connection untagged row); never let `client.ts` bare-ID owner pin lookup
  // redirect the fetch to a colliding foreign hint.
  const skipOlderOwnerPin = Boolean(
    stored.ownerRoute ||
      stored.connectionId === null ||
      startForegroundConn ||
      getSessionOwnerHints(storedSessionId).length > 0 ||
      $sessionTiles.get().some(tile => tile.storedSessionId === storedSessionId)
  )
  const tailRefresh = createTranscriptTailRefresh()
  try {
    const latest = await getLatestSessionMessages(storedSessionId, profileScope, {
      skipOwnerPin: true,
      tailCapture: tailRefresh.sink
    })
    const replayAtReturn = pendingSessionReplay(runtimeSessionId)

    if (replayAtReturn && !(await replayAtReturn)) {
      return
    }

    // Re-checked after every await: reads the fresh store each time, including
    // confirming the resolved owner has not changed or turned ambiguous while
    // the read was in flight.
    const stale = () => {
      if (
        requestId !== requestSequenceRef.current ||
        busyRef.current ||
        tileRuntimeOwnsLiveState(runtimeSessionId) ||
        transcriptChangedDuringRead(messagesAtRequest, $sessionStates.get()[runtimeSessionId]?.messages) ||
        selectedStoredSessionIdRef.current !== storedSessionId ||
        activeSessionIdRef.current !== runtimeSessionId ||
        hostsOtherSession()
      ) {
        return true
      }

      if (!stored.ownerRoute && stored.connectionId !== null && activeConnectionIdNow() !== startForegroundConn) {
        return true
      }

      const liveOwner = resolveSession(storedSessionId, runtimeSessionId)

      return !liveOwner || transcriptSignatureKey(liveOwner, storedSessionId, activeConnectionIdNow()) !== signatureKey
    }

    const current = $sessionStates.get()[runtimeSessionId]

    if (stale()) {
      return
    }

    // Same rule as the warm-activation guard (use-session-actions/index.ts):
    // publishing the page would blank the thread and trip the routed loading
    // branch. Bail before the signature write so the next usable page is not
    // deduped away.
    if (emptyPageOverPopulatedTranscript(latest.messages, current, storedSessionId)) {
      return
    }

    const signature = sessionMessagesSignature(latest.messages)

    if (signatureRef.current.get(signatureKey) === signature) {
      // Restore any LRU-evicted paging entry without overwriting an active
      // backfill or retention-rewind boundary.
      tailRefresh.seedIfMissing()

      return
    }

    const messages = await extendRefreshPageToOverlap(
      toChatMessages(latest.messages),
      current?.messages ?? [],
      olderPageReader(storedSessionId, profileScope, latest, skipOlderOwnerPin ? { skipOwnerPin: true } : undefined)
    )

    if (stale()) {
      return
    }

    signatureRef.current.set(signatureKey, signature)

    let graftedMessages: ChatMessage[] | undefined
    updateSessionState(
      runtimeSessionId,
      state => {
        graftedMessages = graftRefreshedTailOntoBackfill(messages, state.messages)

        return {
          ...state,
          // The refresh re-reads only the newest tail page; graft it onto any
          // older pages "Show earlier" already backfilled instead of clobbering
          // them (see transcript-backfill). Trailing client-local system notices
          // (fallback switch, #126422) are re-grafted last.
          messages: preserveLocalSystemNotices(
            preserveLocalAssistantErrors(
              preserveLocalPendingTurnMessages(graftedMessages, state.messages),
              state.messages
            ),
            state.messages
          )
        }
      },
      storedSessionId
    )
    tailRefresh.commit(messagesAtRequest, graftedMessages)
  } catch {
    // Non-fatal: the next change event or manual resume can hydrate the view.
  } finally {
    tailRefresh.cancel()
  }
}

// Cron sessions are written by a background scheduler tick, messaging turns by
// the background gateway (Telegram, WeChat, Discord, …) — neither signals the
// desktop websocket directly. Backends with the change watcher broadcast
// `cron.changed` / `sessions.changed` when those on-disk writes land, so the
// timers below become slow safety-net backstops; against an older backend
// (no `change_events` on gateway.ready) they stay at the legacy cadence.
const CRON_POLL_INTERVAL_MS = 30_000
const CRON_BACKSTOP_INTERVAL_MS = 5 * 60_000
const MESSAGING_POLL_INTERVAL_MS = 10_000
const ACTIVE_MESSAGING_SESSION_POLL_INTERVAL_MS = 5_000
const ACTIVE_MESSAGING_SESSION_BACKSTOP_INTERVAL_MS = 30_000
// Match the TUI's live-session refresh cadence. Auto-compression can rotate a
// stored session id while its turn keeps running; until the next snapshot the
// sidebar row points at the new id while the renderer still knows the old one.
// A 15s cadence made that healthy transition look finished long enough to be
// alarming (and clicking the row appeared to "fix" it by touching the live
// session). This snapshot is small and already polled at 1.5s by the TUI.
const LIVE_SESSION_STATUS_POLL_INTERVAL_MS = 1_500
// With change events the snapshot re-pulls on `sessions.changed` (leading-edge,
// then coalesced during bursts), so the interval only covers the degraded-socket
// edge the stream can't replay (see rehydrateLiveSessionStatuses) — matching
// `CRON_BACKSTOP_INTERVAL_MS` instead of polling every 30 s while idle.
export const LIVE_SESSION_STATUS_BACKSTOP_INTERVAL_MS = 5 * 60_000
// Minimum gap between consecutive `sessions.changed`-triggered `session.active_list`
// snapshots during bursts (e.g. many subagents flushing every 2 s). The first
// tick still runs immediately; trailing ticks inside the gap collapse into one.
export const LIVE_SESSION_STATUS_TICK_GAP_MS = 5_000
// A typing burst keeps the composer's contentEditable input handling on the
// same renderer main thread as the list refresh above (#95033): with a large
// session store, one refresh pass can block keystroke echo long enough that
// input visibly stalls. While the keyboard is warm — any keydown in this
// renderer window, not just the composer — hold that pass and land it once
// shortly after the last keypress. Sidebar staleness during a burst is
// accepted; the lighter polls (active_list snapshot, cron, transcript
// backstops) keep their cadence because they carry liveness, not the heavy
// list reconciliation.
const TYPING_BURST_QUIET_MS = 1_500
// Returning to the window fires both `visibilitychange` and `focus`, and a
// rapid cmd-tab switch fires another pair seconds later. The return refresh
// (#125532) is signature-gated downstream, but collapses to one read per
// return instead — the transcript it protects is only readable behind a
// socket the window just regained.
export const TRANSCRIPT_RETURN_REFRESH_MIN_GAP_MS = 5_000

interface LiveSessionStatusItem {
  id?: string
  last_active?: number
  session_key?: string
  source?: null | string
  status?: 'idle' | 'starting' | 'waiting' | 'working'
}

interface LiveSessionStatusResponse {
  sessions?: LiveSessionStatusItem[]
}

// Runtime ids this poll has seen live, per connection and profile. A profile only
// ever reaps what its OWN snapshot previously reported: background profiles are
// served by different gateways and never appear in this profile's active_list,
// so an unscoped reap would dark out every other profile's running rows.
const liveRuntimeIdsByScope = new Map<string, Map<string, string>>()

// Renderer-wide keyboard warmth, tracked at module scope like the live-runtime
// bookkeeping above: any keydown anywhere in the window marks activity, and a
// burst stays warm for TYPING_BURST_QUIET_MS after the last key. IME
// composition still emits keydown (keyCode 229), so one listener covers both.
let lastRendererInputAt = 0

/** Record renderer-wide keyboard activity (wired to a capture-phase window
 *  keydown listener by useBackgroundSync). */
export function noteRendererKeyboardActivity(nowMs = Date.now()): void {
  lastRendererInputAt = nowMs
}

/** True while a typing burst is still warm enough to hold the heavy list
 *  refresh (see TYPING_BURST_QUIET_MS). */
export function isTypingBurstActive(nowMs = Date.now()): boolean {
  return nowMs - lastRendererInputAt < TYPING_BURST_QUIET_MS
}

function remainingTypingQuietMs(nowMs: number): number {
  return Math.max(0, TYPING_BURST_QUIET_MS - (nowMs - lastRendererInputAt))
}

/** Forget keyboard history — test isolation only (mirrors
 *  resetLiveRuntimeTracking). */
export function resetTypingActivityTracking(): void {
  lastRendererInputAt = 0
}

/** Whether a live-status row says something the renderer mirror does not. An idle row this
 *  window holds no state for carries nothing: no state already reads as idle. The snapshot lists
 *  every session the gateway holds (thousands of idle cron rows on a big state.db), and publishing
 *  a state per idle row re-spread the whole map and re-ran every status computed each time, which
 *  froze the renderer a few seconds after launch (#173708). */
function snapshotDiffers(
  existing: ClientSessionState | undefined,
  storedSessionId: string,
  busy: boolean,
  needsInput: boolean
): boolean {
  if (!existing) {
    return busy || needsInput
  }

  return existing.storedSessionId !== storedSessionId || existing.busy !== busy || existing.needsInput !== needsInput
}

// Stream writes start from the held cache, not the sidebar mirror. A mirror-only
// repair would be undone by the very next tool event, firing a false completion.
function applyLiveStatus(
  runtimeId: string,
  storedSessionId: string,
  working: boolean,
  needsInput: boolean,
  scope: string
): boolean {
  const existing = $sessionStates.get()[runtimeId]
  // A recycled runtime must not inherit another chat's Stop or pending submit.
  const sameChat = !existing?.storedSessionId || existing.storedSessionId === storedSessionId

  // An unstamped poll during Stop's wind-down cannot claim a new execution.
  if (working && sameChat && existing?.interrupted) {
    return false
  }

  // Between submit and first payload even a fresh idle snapshot can trail the local turn.
  const busy = working || Boolean(sameChat && existing?.awaitingResponse && !existing.sawAssistantPayload)

  if (snapshotDiffers(existing, storedSessionId, busy, needsInput)) {
    if (!writeSessionState(runtimeId, state => ({ ...state, storedSessionId, busy, needsInput }), storedSessionId)) {
      return false
    }
  }

  if (busy) {
    noteLiveSnapshot($sessionStates.get()[runtimeId], scope)
  }

  return true
}

/** One gateway's answer to a live-status read. `refused`: an older gateway without the method, so no later read will
 *  confirm its parked turns either. Null: the read failed, which proves nothing about any turn; the next poll asks
 *  again. */
async function readLiveList(
  pending: Promise<LiveSessionStatusResponse>
): Promise<{ list: LiveSessionStatusResponse; refused: boolean } | null> {
  try {
    return { list: await pending, refused: false }
  } catch (error) {
    return isMissingRpcMethod(error) ? { list: {}, refused: true } : null
  }
}

/** A runtime this profile's snapshot reported live LAST poll but not this one
 *  has ended: the gateway reaps a session out of `_sessions` when its turn
 *  completes and its transport goes away. Settle it through the normal publish
 *  path so the busy→idle transition fires — that edge is what clears the
 *  spinner AND marks the row unread ("your turn"). Only ids this profile
 *  previously saw are eligible, so another profile's live rows are untouched. */
function reapVanishedRuntimes(
  previouslyLive: ReadonlyMap<string, string> | undefined,
  seen: Map<string, string>,
  ownsSnapshot: (runtimeId: string, storedId: string) => boolean,
  stateAtRequest: Record<string, ClientSessionState>
): void {
  for (const [runtimeSessionId, expectedStoredId] of previouslyLive ?? []) {
    if (seen.has(runtimeSessionId) || !ownsSnapshot(runtimeSessionId, expectedStoredId)) {
      continue
    }

    const existing = $sessionStates.get()[runtimeSessionId]

    if (existing?.storedSessionId !== expectedStoredId) {
      continue
    }

    if (existing !== stateAtRequest[runtimeSessionId]) {
      seen.set(runtimeSessionId, expectedStoredId)

      continue
    }

    if (existing.busy || existing.needsInput || existing.awaitingResponse) {
      writeSessionState(
        runtimeSessionId,
        state => ({
          ...state,
          awaitingResponse: false,
          busy: false,
          needsInput: false,
          streamId: null,
          turnStartedAt: null,
          turnLive: false,
          // The vanished turn may never send its last tool.complete.
          messages: sealOpenToolParts(state.messages)
        }),
        expectedStoredId
      )
    }
  }
}

/** Restore sidebar liveness after a renderer/backend reconnect. Stream events
 * normally own these states, but events emitted while Desktop was disconnected
 * cannot be replayed. `session.active_list` is the authoritative in-memory
 * snapshot and does not resume, focus, or otherwise mutate a chat.
 *
 * The snapshot is authoritative about ABSENCE too. A turn that ends while the
 * websocket is degraded — a remote gateway over a flaky link, a reconnect, a
 * profile swap — drops out of `_sessions` without Desktop ever seeing the
 * `running: false` edge, so the row keeps spinning and the busy→idle transition
 * that paints the green "your turn" dot never fires. Reaping runtimes that
 * vanish between polls restores both.
 *
 * `askedFor` limits the snapshot to those parked turns: the answer of a backend
 * this window does not poll, or of one with no list. A turn parked after the
 * request left is not among them. */
export function rehydrateLiveSessionStatuses(
  response: LiveSessionStatusResponse,
  nowMs = Date.now(),
  profileKey = 'default',
  stateAtRequest = $sessionStates.get(),
  connectionId: null | string = null,
  askedFor?: ReadonlySet<ParkedReconnect>
): void {
  const backend = backendScopeKey(connectionId, profileKey)
  const scope = registryBackendScopeKey(connectionId, profileKey)
  const ownsParked = ownsParkedReconnect(scope)
  const answersFor = (parked?: ParkedReconnect) => !askedFor || Boolean(parked && askedFor.has(parked))
  const ownsSnapshot = (runtimeId: string, storedId: string) =>
    matchesLiveSnapshot(runtimeId, scope) && matchesParkedReconnect(runtimeId, storedId, ownsParked)
  const previouslyLive = liveRuntimeIdsByScope.get(backend)
  const seen = new Map<string, string>()
  const workingStoredIds = new Set<string>()

  for (const session of response.sessions ?? []) {
    const runtimeSessionId = session.id?.trim()
    const storedSessionId = session.session_key?.trim()
    const needsInput = session.status === 'waiting'
    const working = session.status === 'working' || needsInput
    // A queued turn shows no spinner yet, but it has not finished either.
    const unfinished = working || session.status === 'starting'

    if (!runtimeSessionId || !storedSessionId || !ownsSnapshot(runtimeSessionId, storedSessionId)) {
      continue
    }

    if (!answersFor(parkedReconnects.get(storedSessionId))) {
      continue
    }

    const prevStoredId = previouslyLive?.get(runtimeSessionId)
    noteLiveSessionSource(storedSessionId, session.source, profileKey)

    if (unfinished) {
      workingStoredIds.add(storedSessionId)
    }

    // The active-list response is an async snapshot. Stream events can start
    // or finish this turn after the request begins but before its response is
    // applied. In that case the event state is newer: an old idle row must not
    // finish a live turn, and an old working row must not revive a terminal one.
    const current = $sessionStates.get()[runtimeSessionId]

    if (current !== stateAtRequest[runtimeSessionId]) {
      seen.set(
        runtimeSessionId,
        current?.storedSessionId === storedSessionId ? storedSessionId : (prevStoredId ?? storedSessionId)
      )

      continue
    }

    if (!applyLiveStatus(runtimeSessionId, storedSessionId, working, needsInput, scope)) {
      if (prevStoredId) {
        seen.set(runtimeSessionId, prevStoredId)
      }

      continue
    }

    seen.set(runtimeSessionId, storedSessionId)

    if (unfinished) {
      // A poll that still lists the turn is an event: reset the silence
      // clock so a quiet tool call is not checked early. 'starting' is the
      // agent build for a turn the backend accepted (a cold local model); it
      // feeds the clock without claiming a spinner, since a lazy resume
      // builds with no turn at all.
      noteSessionEvent(runtimeSessionId)
    }

    if (!working) {
      setSessionStalled(storedSessionId, false)

      continue
    }

    const lastActiveMs = Number(session.last_active) * 1000

    const isQuiet =
      session.status === 'working' &&
      Number.isFinite(lastActiveMs) &&
      lastActiveMs > 0 &&
      nowMs - lastActiveMs >= SESSION_WATCHDOG_TIMEOUT_MS

    setSessionStalled(storedSessionId, isQuiet)
  }

  if (askedFor) {
    // The skipped rows are unknown, not gone. Keep them for this backend's next full read to judge.
    liveRuntimeIdsByScope.set(backend, new Map([...(previouslyLive ?? []), ...seen]))
  } else {
    reapVanishedRuntimes(previouslyLive, seen, ownsSnapshot, stateAtRequest)
    liveRuntimeIdsByScope.set(backend, seen)
  }

  // A turn that started just before the drop may never have been polled.
  // Its own source can confirm it ended, but another gateway's absence cannot.
  confirmReconnectSettlesExcept(workingStoredIds, parked => answersFor(parked) && ownsParked(parked))
}

/** Ask a backend this window is not polling about the turns a reconnect parked
 *  for it. Only those: a row painted from its other turns would have no later
 *  poll to clear it. */
async function settleParkedTurns(owner: SessionOwnerRoute | string, requestGateway: GatewayRequester): Promise<void> {
  const { connectionId, profile } = typeof owner === 'string' ? { connectionId: null, profile: owner } : owner
  const stateAtRequest = $sessionStates.get()
  const askedFor = new Set(parkedReconnects.values())
  const answer = await readLiveList(requestForSessionProfile(owner, requestGateway, 'session.active_list'))

  if (answer) {
    rehydrateLiveSessionStatuses(answer.list, Date.now(), profile, stateAtRequest, connectionId, askedFor)
  }
}

/** The backend a live-status read is for: the owner captured at dispatch time (the dispatcher can probe unlisted
 *  sessions asynchronously), else the one known before the request. */
function polledBackend(
  dispatched: DispatchedSessionRpcOwner | undefined,
  known: { owner: SessionOwnerScope; primary: PrimaryIdentity | null },
  active: { connectionId: null | string; profile: string }
): { connectionId: null | string; profile: string } {
  const { owner, primary } = dispatched ?? known

  if (typeof owner !== 'string') {
    return owner ?? active
  }

  // Routing a bare profile can establish that it shares the primary socket.
  if (primary && isPrimaryRider(owner, primary)) {
    return { connectionId: primary.connectionId, profile: owner }
  }

  return { connectionId: dispatched ? dispatched.connectionId : primaryConnectionForProfile(owner), profile: owner }
}

/** Params for the live-status poll. With a session open the session RPC
 *  dispatcher routes it to that session's owner, so it names nothing. With none
 *  open it rides the active socket, and a profile that shares the primary socket
 *  (a Webapp tab's live pick, a native local profile, a global remote) is only
 *  reached by naming it: the socket answers an unnamed request for its own
 *  profile, and the sidebar would paint that profile's turns instead of the
 *  selected one's.
 *
 *  The published descriptor is not enough on its own: a reconnect republishes
 *  the primary's own descriptor (sharedPrimary false, local or remote) while the
 *  picked profile stays selected. So a descriptor that isn't the selected
 *  profile's own asks main for the selected profile's route, the check
 *  requestGatewayForProfile routes by. The selected profile's own descriptor
 *  asks nothing. */
async function liveStatusParams(activeGatewayProfile: string): Promise<Record<string, unknown>> {
  const connection = $connection.get()

  if ($focusedStoredSessionId.get() || !connection) {
    return {}
  }

  if (connection.sharedPrimary === true) {
    return { profile: activeGatewayProfile }
  }

  const ownSocket =
    Boolean(connection.profile?.trim()) &&
    normalizeProfileKey(connection.profile) === normalizeProfileKey(activeGatewayProfile)

  return !ownSocket && (await sharedPrimaryRoute(activeGatewayProfile)) ? { profile: activeGatewayProfile } : {}
}

/** Forget every profile's live-runtime bookkeeping. A gateway wipe already
 *  drops the session states these ids point at, so a carried-over set would
 *  only reap runtimes that no longer exist. */
export function resetLiveRuntimeTracking(): void {
  liveRuntimeIdsByScope.clear()
}

interface BackgroundSyncParams {
  activeConnectionId: null | string
  activeGatewayProfile: string
  activeIsMessaging: boolean
  activeSessionId: null | string
  activeStoredSessionId: null | string
  freshDraftReady: boolean
  gatewayState: string
  refreshActiveTranscript: () => Promise<unknown> | unknown
  refreshCronJobs: () => Promise<unknown> | unknown
  refreshCurrentModel: (force?: boolean) => Promise<unknown> | unknown
  refreshHermesConfig: () => Promise<unknown> | unknown
  refreshMessagingSessions: () => Promise<unknown> | unknown
  refreshSessions: () => Promise<unknown> | unknown
  requestGateway: GatewayRequester
  updateSessionState: (
    sessionId: string,
    updater: (state: ClientSessionState) => ClientSessionState,
    storedSessionId?: string | null
  ) => ClientSessionState
}

/** Poll a callback while the tab is visible, on `intervalMs`; re-checks on tab
 *  re-focus. On battery the cadence stretches (see store/power) — these are
 *  safety-net refreshes, not the live path, so they're the right thing to slow
 *  when the machine is spending its charge. Returns nothing — meant to live
 *  inside an effect. */
export function windowIsActivelyViewed({
  focused,
  visibilityState
}: {
  focused: boolean
  visibilityState: DocumentVisibilityState
}): boolean {
  return visibilityState === 'visible' && focused
}

function visiblePoll(intervalMs: number, tick: () => void): () => void {
  // Returning to the window fires both `visibilitychange` and `focus`, and a
  // burst of app switches can fire many more while each poll did its own work
  // immediately — every return re-read sessions, cron, the transcript and the
  // messaging lists even when the previous pass was 200ms ago. Interval ticks
  // always run; only an event-triggered pass waits out this floor.
  const focusCooldownMs = Math.min(intervalMs, 5_000)
  let lastRunAt = -Infinity

  const viewed = () =>
    windowIsActivelyViewed({ focused: document.hasFocus(), visibilityState: document.visibilityState })

  const runOnInterval = () => {
    if (!viewed()) {
      return
    }

    lastRunAt = Date.now()
    tick()
  }

  const runOnReturn = () => {
    if (!viewed()) {
      return
    }

    const now = Date.now()

    if (now - lastRunAt < focusCooldownMs) {
      return
    }

    lastRunAt = now
    tick()
  }

  const runOnWake = () => {
    lastRunAt = Date.now()
    tick()
  }

  let intervalId = window.setInterval(runOnInterval, batteryPollInterval(intervalMs, $onBattery.get()))

  const unsubscribeBattery = $onBattery.listen(onBattery => {
    window.clearInterval(intervalId)
    intervalId = window.setInterval(runOnInterval, batteryPollInterval(intervalMs, onBattery))
  })

  document.addEventListener('visibilitychange', runOnReturn)
  window.addEventListener('focus', runOnReturn)
  const unsubscribePower = window.hermesDesktop?.onPowerResume?.(runOnWake)

  return () => {
    unsubscribeBattery()
    unsubscribePower?.()
    window.clearInterval(intervalId)
    document.removeEventListener('visibilitychange', runOnReturn)
    window.removeEventListener('focus', runOnReturn)
  }
}

/**
 * Keeps app data live while the gateway is open: an on-connect reseed (model /
 * profile / sessions + relative-cwd resolution), the cron / messaging /
 * open-transcript visibility polls, and the fresh-draft model/config reseed.
 * All the "the desktop websocket won't tell us, so poll" logic in one place.
 */
export function useBackgroundSync({
  activeConnectionId,
  activeGatewayProfile,
  activeIsMessaging,
  activeSessionId,
  activeStoredSessionId,
  freshDraftReady,
  gatewayState,
  refreshActiveTranscript,
  refreshCronJobs,
  refreshCurrentModel,
  refreshHermesConfig,
  refreshMessagingSessions,
  refreshSessions,
  requestGateway,
  updateSessionState
}: BackgroundSyncParams): void {
  useLiveWorkRoster()
  const changeEventsAvailable = useStore($changeEventsAvailable)
  const cronChangeTick = useStore($cronChangeTick)
  const activeTranscriptRefreshPendingRef = useRef<string | null>(null)
  const activeTranscriptReadRef = useRef<{ sessionKey: string; preservePending: boolean } | null>(null)
  // Tile reconcile state (#93942 slice 1): per-tile sequence guards + transcript
  // signatures, so no-change ticks, closed tiles, and parallel scoped updates stay isolated.
  const tileRequestSequenceRef = useRef(0)
  const tileRequestSequencesRef = useRef(new Map<string, number>())
  const tileSignatureRef = useRef(new Map<string, string>())
  // Tile reconciliation reads each runtime's live state directly from
  // $sessionStates; the primary chat's $busy atom has no authority over tiles.

  const requestActiveTranscriptRefresh = useCallback(
    (preservePending: boolean) => {
      if (!activeStoredSessionId || !activeSessionId) {
        return
      }

      const storedSessionId = activeStoredSessionId
      const runtimeSessionId = activeSessionId
      const sessionKey = `${storedSessionId}:${runtimeSessionId}`

      if (preservePending) {
        activeTranscriptRefreshPendingRef.current = sessionKey
      }

      if ($busy.get() || tileRuntimeOwnsLiveState(runtimeSessionId)) {
        return
      }

      if (preservePending && activeTranscriptRefreshPendingRef.current === sessionKey) {
        activeTranscriptRefreshPendingRef.current = null
      }

      const read = { sessionKey, preservePending }
      activeTranscriptReadRef.current = read
      void Promise.resolve(refreshActiveTranscript()).finally(() => {
        // A superseded request cannot retire the replacement's observation.
        if (activeTranscriptReadRef.current === read) {
          activeTranscriptReadRef.current = null
        }
      })
    },
    [activeSessionId, activeStoredSessionId, refreshActiveTranscript]
  )

  // eslint-disable-next-line hermes-desktop/no-atom-mirrored-ref -- request obligations updated by synchronous subscriptions, not mirrored atom values
  useEffect(() => {
    if (gatewayState !== 'open' || !activeSessionId || !activeStoredSessionId) {
      return
    }

    const sessionKey = `${activeStoredSessionId}:${activeSessionId}`
    let disposed = false
    let queued = false

    const isCurrent = () =>
      $activeSessionId.get() === activeSessionId && $selectedStoredSessionId.get() === activeStoredSessionId

    const isLive = () => $busy.get() || tileRuntimeOwnsLiveState(activeSessionId)
    let stopHoldTimer: null | ReturnType<typeof setTimeout> = null

    // A Stop hold whose receipt never comes ends on the clock, not on a store
    // write, so wake the observer once the cooldown runs out.
    const observeWhenStopHoldExpires = () => {
      const state = $sessionStates.get()[activeSessionId]

      if (stopHoldTimer === null && state && stopAwaitsItsReceipt(state, activeSessionId)) {
        stopHoldTimer = setTimeout(() => {
          stopHoldTimer = null
          observe()
        }, recentInterruptRemainingMs(activeSessionId) + 1)
      }
    }

    const observe = () => {
      if (!isCurrent()) {
        return
      }

      if (isLive()) {
        observeWhenStopHoldExpires()

        const read = activeTranscriptReadRef.current

        if (read?.sessionKey === sessionKey) {
          // Queue once, before idle, even when a whole turn fits between RAFs
          // and the legacy $busy mirror never becomes true.
          activeTranscriptReadRef.current = null

          if (read.preservePending) {
            activeTranscriptRefreshPendingRef.current = sessionKey
          }
        }

        return
      }

      if (queued || activeTranscriptRefreshPendingRef.current !== sessionKey) {
        return
      }

      queued = true
      queueMicrotask(() => {
        queued = false

        // Let the canonical publication finish syncing the view before the
        // retry, and never carry it across navigation/profile/connection scope.
        if (!disposed && isCurrent() && !isLive() && activeTranscriptRefreshPendingRef.current === sessionKey) {
          requestActiveTranscriptRefresh(true)
        }
      })
    }

    const unsubscribeState = $sessionStates.listen(observe)
    const unsubscribeBusy = $busy.listen(observe)

    return () => {
      disposed = true
      unsubscribeState()
      unsubscribeBusy()

      if (stopHoldTimer !== null) {
        clearTimeout(stopHoldTimer)
      }

      activeTranscriptReadRef.current = null
      activeTranscriptRefreshPendingRef.current = null
    }
  }, [
    activeConnectionId,
    activeGatewayProfile,
    activeSessionId,
    activeStoredSessionId,
    gatewayState,
    requestActiveTranscriptRefresh
  ])

  useEffect(() => {
    if (gatewayState !== 'open') {
      return
    }

    void refreshCurrentModel()
    void refreshActiveProfile()
    void syncAllProfileAvatarsFromGateway({ connectionId: activeConnectionId, profile: activeGatewayProfile })
    void refreshSessions()

    const detachReturn = attachReturnAndSessionBackstop({
      activeConnectionId,
      activeGatewayProfile,
      isTypingBurstActive,
      onWake: () => {
        void refreshCurrentModel()
        void refreshActiveProfile()
        void refreshSessions()
        void refreshProjects()
        void refreshProjectTree()
      },
      refreshSessions,
      remainingTypingQuietMs
    })

    // A RELATIVE workspace cwd (config `terminal.cwd: .`) renders as "." in the
    // file tree header — resolve it to the backend's absolute path once.
    // Session runtime info still overrides later, and never while a session is
    // active.
    const cwd = $currentCwd.get().trim()

    if (!$activeSessionId.get() && cwd && !/^(\/|[A-Za-z]:[\\/])/.test(cwd)) {
      void requestGateway<{ cwd?: string }>('config.get', { key: 'project', cwd })
        .then(info => {
          if (info.cwd && !$activeSessionId.get()) {
            setCurrentCwd(info.cwd)
          }
        })
        .catch(() => undefined)
    }

    return detachReturn
  }, [activeConnectionId, activeGatewayProfile, gatewayState, refreshCurrentModel, refreshSessions, requestGateway])

  // Reconnect backstop (#94779): turns that finished while the socket was
  // down never replay their sessions.changed tick, so the open transcript
  // stayed stale until the user reopened it. Pull one signature-gated tail on
  // every (re)connect — a no-change read costs nothing. Keyed on the
  // connection, not the session, so a plain session switch adds no read;
  // messaging transcripts already refresh on open in their own effect below.
  useEffect(() => {
    if (gatewayState === 'open' && !activeIsMessaging && activeSessionId && activeStoredSessionId) {
      requestActiveTranscriptRefresh(true)
    }
    // eslint-disable-next-line react-hooks/exhaustive-deps -- connect-scoped: session deps would fire on every switch
  }, [activeConnectionId, activeGatewayProfile, gatewayState])

  // A live turn that goes quiet is checked against the backend that runs it
  // (store/session-states onEventSilence), not against this window's poll
  // cadence, which pauses while unfocused and slows on battery. When that
  // backend reports the turn over, the stored transcript catches up the
  // reply its lost end events would have carried.
  useEffect(
    () =>
      setLiveTurnBackend({
        request: requestGateway,
        refreshTranscript: (runtimeSessionId, storedSessionId) => {
          const target = resolveTranscriptHydrationTarget(storedSessionId, runtimeSessionId)

          if (target.status === 'ambiguous') {
            return Promise.resolve()
          }

          return hydrateStoredSessionTranscript({
            attempts: 3,
            isOwnerStillConfirmed: target.isOwnerStillConfirmed,
            runtimeSessionId,
            skipOwnerPin: target.skipOwnerPin,
            storedProfile: target.storedProfile,
            storedSessionId,
            updateSessionState
          })
        }
      }),
    [requestGateway, updateSessionState]
  )

  // Wake/return backstop (#125532): a socket that zombie-survives laptop sleep
  // never transitions gatewayState, so the reconnect backstop above cannot
  // fire, and replies that completed while the machine slept leave the open
  // transcript behind. Catch up when the window is viewed again;
  // the reconcile is signature-gated, so an unchanged transcript costs one
  // cheap tail read. Messaging transcripts keep their own visible poll below.
  useEffect(() => {
    if (gatewayState !== 'open' || activeIsMessaging) {
      return
    }

    let lastRefreshAt = 0

    const runTranscriptRefresh = () => {
      lastRefreshAt = Date.now()

      // The main pane resolves only with a selected session; a workspace whose
      // pane shows just bot tiles has none, and the tile reconcile below still
      // owes those tiles their catch-up.
      if (activeSessionId && activeStoredSessionId) {
        requestActiveTranscriptRefresh(true)
      }

      // Workspace tiles share the zombie-socket blind spot: the sessions.changed
      // tick that would have reconciled them does not replay on wake, and bot
      // canonical chats never resolve through the main-pane path. The shared
      // signature gate keeps a no-change pass free (#125532).
      void reconcileTileTranscripts({
        requestSequenceRef: tileRequestSequenceRef,
        signatureRef: tileSignatureRef,
        tileRequestSequencesRef,
        updateSessionState
      })
    }

    const refreshOnReturn = (event?: Event) => {
      // Each leg gates on its own signal: a window that is visible but never
      // focused (another app in front, a secondary space, read without
      // clicking) drops the visibility leg under a combined focused gate, and
      // the focus leg it would wait for never arrives — the return refresh is
      // lost for a window the user is reading.
      const viewed = event?.type === 'visibilitychange' ? document.visibilityState === 'visible' : document.hasFocus()

      if (!viewed) {
        return
      }

      const now = Date.now()

      if (now - lastRefreshAt < TRANSCRIPT_RETURN_REFRESH_MIN_GAP_MS) {
        return
      }

      runTranscriptRefresh()
    }

    document.addEventListener('visibilitychange', refreshOnReturn)
    window.addEventListener('focus', refreshOnReturn)
    const unsubscribePower = window.hermesDesktop?.onPowerResume?.(runTranscriptRefresh)

    return () => {
      document.removeEventListener('visibilitychange', refreshOnReturn)
      window.removeEventListener('focus', refreshOnReturn)
      unsubscribePower?.()
    }
  }, [
    activeIsMessaging,
    activeSessionId,
    activeStoredSessionId,
    gatewayState,
    requestActiveTranscriptRefresh,
    updateSessionState
  ])

  // A reconnect loses renderer-only working/attention atoms while the backend
  // keeps the actual turns alive. Re-seed from the gateway's in-memory session
  // registry immediately, then re-pull on every sessions.changed broadcast; a
  // slow visible poll remains as the backstop for the degraded-socket edge the
  // stream cannot replay (legacy cadence against older backends).
  useEffect(() => {
    if (gatewayState !== 'open') {
      return
    }

    let cancelled = false
    let inFlight = false
    let refreshPending = false
    const askingParked = new Set<string>()

    // The poll answers for one backend. A reconnect also parks turns of the
    // other profiles and gateways this window follows, so each owner is asked
    // for its own until it answers; a settled or revived turn is parked no more.
    const askParkedOwners = (polled: string | undefined) => {
      for (const [scope, owner] of parkedReconnectOwners()) {
        if (scope !== polled && !askingParked.has(scope)) {
          askingParked.add(scope)
          void settleParkedTurns(owner, requestGateway).finally(() => askingParked.delete(scope))
        }
      }
    }

    const refreshLiveStatuses = async () => {
      if (cancelled) {
        return
      }

      if (inFlight) {
        refreshPending = true

        return
      }

      inFlight = true
      const stateAtRequest = $sessionStates.get()
      let polled: string | undefined

      try {
        const params = await liveStatusParams(activeGatewayProfile)
        const owner = sessionRpcOwner($focusedStoredSessionId.get() ?? $selectedStoredSessionId.get())
        const known = { owner, primary: typeof owner === 'string' ? primaryIdentity(owner) : null }
        const pending = requestGateway<LiveSessionStatusResponse>('session.active_list', params)
        const answer = await readLiveList(pending)
        const dispatched = dispatchedSessionRpcOwner(pending)

        if ((answer || dispatched) && !cancelled) {
          const active = { connectionId: activeConnectionId, profile: activeGatewayProfile }
          const { connectionId, profile } = polledBackend(dispatched, known, active)
          polled = backendScopeKey(connectionId, profile)

          // A refusal leaves the sidebar as it was — except completions the reconnect
          // reconcile parked for this gateway: they light now (the pre-#113029
          // behaviour) rather than never.
          if (answer) {
            const askedFor = answer.refused ? new Set(parkedReconnects.values()) : undefined
            rehydrateLiveSessionStatuses(answer.list, Date.now(), profile, stateAtRequest, connectionId, askedFor)
          }
        }
      } catch {
        // The route lookup failed, so no gateway was asked. The next poll retries.
      } finally {
        inFlight = false

        if (!cancelled) {
          askParkedOwners(polled)
        }

        if (refreshPending && !cancelled) {
          refreshPending = false
          void refreshLiveStatuses()
        }
      }
    }

    let lastTickRefreshAt = -Infinity
    let tickTimer: null | number = null

    const scheduleTickRefresh = () => {
      if (cancelled) {
        return
      }

      const now = Date.now()
      const since = now - lastTickRefreshAt

      if (since >= LIVE_SESSION_STATUS_TICK_GAP_MS) {
        if (tickTimer !== null) {
          window.clearTimeout(tickTimer)
          tickTimer = null
        }

        lastTickRefreshAt = now
        void refreshLiveStatuses()

        return
      }

      if (tickTimer === null) {
        tickTimer = window.setTimeout(() => {
          tickTimer = null

          if (!cancelled) {
            lastTickRefreshAt = Date.now()
            void refreshLiveStatuses()
          }
        }, LIVE_SESSION_STATUS_TICK_GAP_MS - since)
      }
    }

    const unsubscribe = $sessionsChangeTick.listen(tick => {
      const notice = sessionsChangeNoticeForTick(tick)

      if (sessionsNoticeMatchesOwner(notice, activeConnectionId, activeGatewayProfile)) {
        scheduleTickRefresh()
      }
    })

    const dispose = visiblePoll(
      changeEventsAvailable ? LIVE_SESSION_STATUS_BACKSTOP_INTERVAL_MS : LIVE_SESSION_STATUS_POLL_INTERVAL_MS,
      () => void refreshLiveStatuses()
    )

    void refreshLiveStatuses()

    return () => {
      cancelled = true

      if (tickTimer !== null) {
        window.clearTimeout(tickTimer)
        tickTimer = null
      }

      unsubscribe()
      dispose()
    }
    // Keep the in-flight guard alive across change ticks; a slow response must
    // not create a new request (and invalidate the old result) on every tick.
  }, [activeConnectionId, activeGatewayProfile, changeEventsAvailable, gatewayState, requestGateway])

  useScopedSessionsChangeSync({
    activeConnectionId,
    activeGatewayProfile,
    activeSessionId,
    activeStoredSessionId,
    changeEventsAvailable,
    gatewayState,
    isTypingBurstActive,
    reconcileTiles: tiles => {
      void reconcileTileTranscripts({
        bypassRosterFingerprintGate: true,
        ...(tiles ? { preserveOtherSignatures: true, tiles } : {}),
        requestSequenceRef: tileRequestSequenceRef,
        signatureRef: tileSignatureRef,
        tileRequestSequencesRef,
        updateSessionState
      })
    },
    refreshMessagingSessions,
    refreshSessions,
    remainingTypingQuietMs,
    requestActiveTranscriptRefresh,
    resolveActiveSession: resolveActiveTranscriptSession,
    resolveActiveSessionState: resolveActiveTranscriptSessionState,
    resolveTileOwner: resolveTileTranscriptOwner
  })

  // Reconcile open hidden Bot Chat tiles as soon as the polled bot roster
  // publishes a new owner-scoped `canonical_session` fingerprint — even when
  // no `sessions.changed` tick fired on this connection (e.g. remote bot host).
  useEffect(() => {
    if (gatewayState !== 'open') {
      return
    }

    return $botRosterCanonicalRows.listen(() => {
      const tiles = $sessionTiles.get()

      const hasChangedHiddenTile = tiles.some(tile => {
        if (!tile.runtimeId || tileRuntimeOwnsLiveState(tile.runtimeId) || $activeSessionId.get() === tile.runtimeId) {
          return false
        }

        const ownerResolution = resolveTileTranscriptOwner(tile)

        if (ownerResolution.status === 'ambiguous') {
          return false
        }

        const resolvedSession = ownerResolution.status === 'resolved' ? ownerResolution.session : undefined

        if (tileListRow(tile.storedSessionId, resolvedSession)) {
          return false
        }

        const rosterTile = resolvedSession?.ownerRoute ? { ...tile, ownerRoute: resolvedSession.ownerRoute } : tile
        const fingerprint = findBotRosterCanonicalFingerprint(rosterTile)

        if (fingerprint === null) {
          return false
        }

        return tileSignatureRef.current.get(tileRowFingerprintKey(tile, resolvedSession)) !== fingerprint
      })

      if (hasChangedHiddenTile) {
        void reconcileTileTranscripts({
          requestSequenceRef: tileRequestSequenceRef,
          signatureRef: tileSignatureRef,
          updateSessionState
        })
      }
    })
  }, [gatewayState, updateSessionState])

  // Keyboard warmth for the deferral above: capture phase on window. Any
  // keydown in this renderer (composer, modal, settings) counts — conservative
  // on purpose. Pure timestamp write, no React state.
  useEffect(() => {
    const markInput = (): void => noteRendererKeyboardActivity()

    window.addEventListener('keydown', markInput, true)

    return () => {
      window.removeEventListener('keydown', markInput, true)
    }
  }, [])

  // Keep the cron-jobs section live without a user action (scheduler ticks in
  // the background). cron.changed (jobs.json moved: CRUD or a scheduler tick's
  // bookkeeping) drives the refresh; the visible poll is the backstop.
  useEffect(() => {
    if (gatewayState !== 'open') {
      return
    }

    if (cronChangeTick > 0) {
      void refreshCronJobs()
    }

    return visiblePoll(
      changeEventsAvailable ? CRON_BACKSTOP_INTERVAL_MS : CRON_POLL_INTERVAL_MS,
      () => void refreshCronJobs()
    )
  }, [changeEventsAvailable, cronChangeTick, gatewayState, refreshCronJobs])

  // projects.changed (projects.db moved: a CLI `hermes projects create`, another
  // window's folder picker, a `set_primary` from the workspace settings) refreshes
  // both the projects list and the sidebar tree — the desktop's own mutations
  // refresh optimistically, so this only needs to cover writers in OTHER
  // processes, exactly the sessions.changed contract (#53046, #56757). The
  // refreshes keep the cached atoms on failure, so an older backend that never
  // broadcasts costs nothing. Subscribed (not mount-read) so a tick that landed
  // before this hook mounted — a stale value from a previous connection —
  // doesn't fire a refresh into a wiped store.
  useEffect(() => {
    if (gatewayState !== 'open') {
      return
    }

    return $projectsChangeTick.listen(tick => {
      if (tick <= 0) {
        return
      }

      const notice = projectsChangeNoticeForTick(tick)
      const treeScope = $profileScope.get() === ALL_PROFILES ? 'all' : activeGatewayProfile

      if (projectsNoticeMatchesOwner(notice, activeConnectionId, activeGatewayProfile)) {
        void refreshProjects()
      }

      if (projectsNoticeMatchesOwner(notice, activeConnectionId, treeScope)) {
        void refreshProjectTree()
      }
    })
  }, [activeConnectionId, activeGatewayProfile, gatewayState])

  // Preserve the pre-existing messaging behavior: refresh once when a
  // messaging transcript opens, then keep its visibility backstop. Desktop
  // sessions never enter this effect and therefore gain no periodic timer.
  useEffect(() => {
    if (gatewayState !== 'open' || !activeIsMessaging || !activeSessionId || !activeStoredSessionId) {
      return
    }

    const runScheduledRefresh = () => requestActiveTranscriptRefresh(false)

    runScheduledRefresh()

    return visiblePoll(
      changeEventsAvailable ? ACTIVE_MESSAGING_SESSION_BACKSTOP_INTERVAL_MS : ACTIVE_MESSAGING_SESSION_POLL_INTERVAL_MS,
      runScheduledRefresh
    )
  }, [
    activeIsMessaging,
    activeSessionId,
    activeStoredSessionId,
    changeEventsAvailable,
    gatewayState,
    requestActiveTranscriptRefresh
  ])

  // Messaging session lists against an older backend: no sessions.changed, so
  // keep the legacy visible poll. (Event-capable backends fold this into the
  // trailing sessions.changed refresh above.)
  useEffect(() => {
    if (gatewayState !== 'open' || changeEventsAvailable) {
      return
    }

    return visiblePoll(MESSAGING_POLL_INTERVAL_MS, () => void refreshMessagingSessions())
  }, [changeEventsAvailable, gatewayState, refreshMessagingSessions])

  // A fresh new-session draft (gateway open, no active session) re-pulls the
  // model + config so the composer pill reflects the profile default.
  useEffect(() => {
    if (gatewayState === 'open' && !activeSessionId && freshDraftReady) {
      void refreshCurrentModel()
      void refreshHermesConfig()
    }
  }, [activeSessionId, freshDraftReady, gatewayState, refreshCurrentModel, refreshHermesConfig])

  // A refused mid-turn pick hands new chats back to the default (deferred-pick.ts) while a draft may already
  // be open: repaint that draft's pill with the default it now launches with.
  useEffect(() => {
    if (gatewayState !== 'open' || activeSessionId) {
      return
    }

    let last = $currentModelSource.get()

    return $currentModelSource.listen(next => {
      const released = last === 'manual' && next === 'default'
      last = next

      if (released) {
        void refreshCurrentModel()
      }
    })
  }, [activeSessionId, gatewayState, refreshCurrentModel])
}
