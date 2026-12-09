import { useEffect, useRef } from 'react'

import { sidebarFetchProfile } from '@/app/session/hooks/bot-mode-fetch-scope'
import { normalizeChangeConnectionId } from '@/store/change-notice-keys'
import { $sidebarShowArchived } from '@/store/layout'
import {
  $sessionsChangeTick,
  createSessionsChangeBatch,
  type MergedSessionsChangeBatch,
  mergeSessionsChangeBatch,
  type SessionsChangeNotice,
  sessionsChangeNoticeForTick,
  sessionsNoticeMatchesOwner
} from '@/store/live-sync'
import { fetchPortalProjectSessions } from '@/store/portal-projects-sync'
import { $profileScope, $sessionListProfileScope, ALL_PROFILES } from '@/store/profile'
import { refreshProjectTree } from '@/store/projects'
import {
  applySessionsChangeDelta,
  batchTouchesSession,
  matchingBatchEntries,
  visibleListConnectionIds
} from '@/store/session-delta-patch'
import type { SessionOwnerRoute } from '@/store/session-request-router'
import { $sessionTiles, type SessionTile } from '@/store/session-states'
import { refreshArchivedSessionsSoon } from '@/store/sidebar-archive'

// Coalesce tick-driven sidebar list refreshes: sessions.changed fires (floored
// to 2s server-side) on every state.db write during a streaming turn, and the
// full list refresh is heavier than the active_list snapshot. Trailing-edge
// scheduled, so the burst's last write always lands.
const SESSIONS_LIST_TICK_GAP_MS = 10_000

interface ResolvedSessionOwner {
  connectionId?: null | string
  ownerRoute?: SessionOwnerRoute
  profile?: null | string
}

type ResolvedTileOwnerResult =
  | { session: ResolvedSessionOwner; status: 'resolved' }
  | { status: 'ambiguous' }
  | { status: 'none' }

export interface ScopedSessionsChangeSyncParams {
  activeConnectionId: null | string
  activeGatewayProfile: string
  activeSessionId: null | string
  activeStoredSessionId: null | string
  changeEventsAvailable: boolean
  gatewayState: string
  isTypingBurstActive: (nowMs: number) => boolean
  reconcileTiles: (tiles?: SessionTile[]) => void
  refreshMessagingSessions: () => Promise<unknown> | unknown
  refreshSessions: () => Promise<unknown> | unknown
  remainingTypingQuietMs: (nowMs: number) => number
  requestActiveTranscriptRefresh: (preservePending: boolean) => void
  resolveActiveSession: (storedSessionId: string, runtimeSessionId: string) => ResolvedSessionOwner | undefined
  resolveActiveSessionState?: (storedSessionId: string, runtimeSessionId: string) => ResolvedTileOwnerResult
  resolveTileOwner?: (tile: SessionTile) => ResolvedTileOwnerResult
}

function activeNoticeScope(
  ctx: Pick<
    ScopedSessionsChangeSyncParams,
    | 'activeConnectionId'
    | 'activeGatewayProfile'
    | 'activeSessionId'
    | 'activeStoredSessionId'
    | 'resolveActiveSession'
    | 'resolveActiveSessionState'
  >
): { connectionId: null | string; profile: string } | null {
  if (!ctx.activeStoredSessionId || !ctx.activeSessionId) {
    return null
  }

  if (ctx.resolveActiveSessionState) {
    const resolved = ctx.resolveActiveSessionState(ctx.activeStoredSessionId, ctx.activeSessionId)

    if (resolved.status === 'ambiguous') {
      return null
    }

    if (resolved.status === 'resolved') {
      const session = resolved.session

      return {
        connectionId: session.ownerRoute?.connectionId ?? (session.connectionId === null ? null : ctx.activeConnectionId),
        profile:
          session.ownerRoute?.targetProfile ??
          session.ownerRoute?.profile ??
          session.profile ??
          ctx.activeGatewayProfile
      }
    }

    return { connectionId: ctx.activeConnectionId, profile: ctx.activeGatewayProfile }
  }

  const activeTarget = ctx.resolveActiveSession(ctx.activeStoredSessionId, ctx.activeSessionId)

  return {
    connectionId:
      activeTarget?.ownerRoute?.connectionId ?? (activeTarget?.connectionId === null ? null : ctx.activeConnectionId),
    profile:
      activeTarget?.ownerRoute?.targetProfile ??
      activeTarget?.ownerRoute?.profile ??
      activeTarget?.profile ??
      ctx.activeGatewayProfile
  }
}

function tileNoticeScope(
  tile: SessionTile,
  ctx: Pick<ScopedSessionsChangeSyncParams, 'activeConnectionId' | 'activeGatewayProfile' | 'resolveTileOwner'>
): { connectionId: null | string; profile: string } | null {
  if (ctx.resolveTileOwner) {
    const resolved = ctx.resolveTileOwner(tile)

    if (resolved.status === 'ambiguous') {
      return null
    }

    if (resolved.status === 'resolved') {
      const session = resolved.session
      const conn =
        session.ownerRoute?.connectionId ?? (session.connectionId === null ? null : ctx.activeConnectionId)
      const profile =
        session.ownerRoute?.targetProfile ??
        session.ownerRoute?.profile ??
        session.profile ??
        ctx.activeGatewayProfile

      return { connectionId: conn, profile }
    }
  }

  return {
    connectionId: tile.ownerRoute?.connectionId ?? ctx.activeConnectionId,
    profile: tile.ownerRoute?.targetProfile ?? tile.ownerRoute?.profile ?? tile.ownerProfile ?? ctx.activeGatewayProfile
  }
}

function noticeRelevantToWindow(
  notice: SessionsChangeNotice,
  ctx: Pick<
    ScopedSessionsChangeSyncParams,
    | 'activeConnectionId'
    | 'activeGatewayProfile'
    | 'activeSessionId'
    | 'activeStoredSessionId'
    | 'resolveActiveSession'
    | 'resolveActiveSessionState'
    | 'resolveTileOwner'
  >
): boolean {
  const listScope = sidebarFetchProfile($sessionListProfileScope.get())
  const treeScope = $profileScope.get() === ALL_PROFILES ? 'all' : ctx.activeGatewayProfile

  for (const conn of visibleListConnectionIds(ctx.activeConnectionId)) {
    if (sessionsNoticeMatchesOwner(notice, conn, listScope)) {
      return true
    }
  }

  if (sessionsNoticeMatchesOwner(notice, ctx.activeConnectionId, treeScope)) {
    return true
  }

  const activeScope = activeNoticeScope(ctx)

  if (activeScope && sessionsNoticeMatchesOwner(notice, activeScope.connectionId, activeScope.profile)) {
    return true
  }

  for (const tile of $sessionTiles.get()) {
    const scope = tileNoticeScope(tile, ctx)

    if (scope && sessionsNoticeMatchesOwner(notice, scope.connectionId, scope.profile)) {
      return true
    }
  }

  return false
}

function refreshStalePortalProjects(
  stalePortalProjects: ReadonlyArray<{ connectionId: null | string; profile: string; projectId: string }>
): void {
  for (const target of stalePortalProjects) {
    void fetchPortalProjectSessions(
      { connectionId: target.connectionId, profile: target.profile },
      target.projectId,
      { force: true }
    )
  }
}

function runDeltaFollowUps(
  result: Awaited<ReturnType<typeof applySessionsChangeDelta>>,
  treeAlreadyRefreshed: boolean,
  runFullListRefresh?: () => void
): void {
  if (runFullListRefresh) {
    if (result.fallbackToFullRefresh) {
      runFullListRefresh()
    } else if (result.touchedArchived && $sidebarShowArchived.get()) {
      refreshArchivedSessionsSoon()
    }
  }

  if (result.needsProjectTreeRefresh && !treeAlreadyRefreshed) {
    void refreshProjectTree()
  }

  refreshStalePortalProjects(result.stalePortalProjects)
}

function executeScopedSessionsChangeBatch(
  batch: MergedSessionsChangeBatch,
  ctx: ScopedSessionsChangeSyncParams
): void {
  const runFullListRefresh = () => {
    // refreshSessions() already fetches and publishes the messaging slice via
    // listSidebarSessions; only fall back to refreshMessagingSessions() if it fails.
    void Promise.resolve(ctx.refreshSessions()).catch(() => {
      void ctx.refreshMessagingSessions()
    })

    if ($sidebarShowArchived.get()) {
      refreshArchivedSessionsSoon()
    }
  }

  if (batch.unscoped) {
    runFullListRefresh()
    void refreshProjectTree()
    ctx.requestActiveTranscriptRefresh(true)
    ctx.reconcileTiles()

    return
  }

  const listScope = sidebarFetchProfile($sessionListProfileScope.get())
  const treeScope = $profileScope.get() === ALL_PROFILES ? 'all' : ctx.activeGatewayProfile
  const visibleConnections = visibleListConnectionIds(ctx.activeConnectionId)
  const listMatch = matchingBatchEntries(batch, visibleConnections, listScope)
  const treeMatch = matchingBatchEntries(
    batch,
    new Set([normalizeChangeConnectionId(ctx.activeConnectionId)]),
    treeScope
  )
  const treeAlreadyRefreshed = treeMatch.fullRefresh || treeMatch.treeChanged

  if (listMatch.fullRefresh) {
    runFullListRefresh()

    // Preserve steady-state deltas for sibling owners (e.g. secondary Portal connections)
    // that arrived in the same coalesced batch as a scoped full refresh on another owner.
    const siblingDeltas = listMatch.entries.filter(
      entry => !entry.fullRefresh && !batch.unscopedConnections.has(normalizeChangeConnectionId(entry.connectionId))
    )

    if (siblingDeltas.length > 0) {
      void applySessionsChangeDelta(siblingDeltas, ctx.activeConnectionId).then(result => {
        runDeltaFollowUps(result, treeAlreadyRefreshed)
      })
    }
  } else if (listMatch.entries.length > 0) {
    void applySessionsChangeDelta(listMatch.entries, ctx.activeConnectionId).then(result => {
      runDeltaFollowUps(result, treeAlreadyRefreshed, runFullListRefresh)
    })
  }

  if (treeAlreadyRefreshed) {
    void refreshProjectTree()
  }

  const activeScope = activeNoticeScope(ctx)

  if (
    activeScope &&
    ctx.activeStoredSessionId &&
    batchTouchesSession(batch, activeScope.connectionId, activeScope.profile, ctx.activeStoredSessionId)
  ) {
    ctx.requestActiveTranscriptRefresh(true)
  }

  const matchedTiles = $sessionTiles.get().filter(tile => {
    const scope = tileNoticeScope(tile, ctx)

    return scope !== null && batchTouchesSession(batch, scope.connectionId, scope.profile, tile.storedSessionId)
  })

  if (matchedTiles.length > 0) {
    ctx.reconcileTiles(matchedTiles)
  }
}

/** Own the scoped `sessions.changed` subscription, trailing-edge batching,
 *  typing-burst deferral, and targeted delta/list/transcript flush lifecycle. */
export function useScopedSessionsChangeSync(params: ScopedSessionsChangeSyncParams): void {
  const { changeEventsAvailable, gatewayState } = params
  // Keep the latest selection/callbacks in a ref so switching chats or
  // profiles never tears down the throttled sessions.changed listener and
  // drops an armed pendingBatch whose seq has already been consumed.
  const ctxRef = useRef(params)
  ctxRef.current = params

  useEffect(() => {
    if (gatewayState !== 'open' || !changeEventsAvailable) {
      return
    }

    let lastRunAt = 0
    let timer: null | number = null
    let typingDeferTimer: null | number = null
    let pendingBatch = createSessionsChangeBatch()

    const run = () => {
      const batch = pendingBatch
      pendingBatch = createSessionsChangeBatch()
      lastRunAt = Date.now()
      executeScopedSessionsChangeBatch(batch, ctxRef.current)
    }

    // Hold the coalesced pass while a typing burst is warm (#95033) so the
    // heavy list work never lands under keystrokes. One timer services every
    // caller: ticks that arrive mid-deferral find it already armed and return.
    // Fire time is the remaining quiet window, not a poll — a later key
    // extends lastRendererInputAt, and the firing callback re-arms if still
    // warm. There is no starvation cap: a continuous burst keeps holding.
    const runWhenKeyboardQuiet = () => {
      const now = Date.now()
      const ctx = ctxRef.current

      if (!ctx.isTypingBurstActive(now)) {
        if (typingDeferTimer !== null) {
          window.clearTimeout(typingDeferTimer)
          typingDeferTimer = null
        }

        run()

        return
      }

      if (typingDeferTimer === null) {
        typingDeferTimer = window.setTimeout(() => {
          typingDeferTimer = null
          runWhenKeyboardQuiet()
        }, ctx.remainingTypingQuietMs(now))
      }
    }

    const unsubscribe = $sessionsChangeTick.listen(tick => {
      const notice = sessionsChangeNoticeForTick(tick)
      const ctx = ctxRef.current

      if (!noticeRelevantToWindow(notice, ctx)) {
        return
      }

      mergeSessionsChangeBatch(pendingBatch, notice)
      const since = Date.now() - lastRunAt

      if (since >= SESSIONS_LIST_TICK_GAP_MS) {
        runWhenKeyboardQuiet()
      } else if (typingDeferTimer === null && timer === null) {
        // Within the gap a pass is already scheduled — trailing timer or a
        // typing deferral. Arming another one here would stack extra passes.
        timer = window.setTimeout(() => {
          timer = null
          runWhenKeyboardQuiet()
        }, SESSIONS_LIST_TICK_GAP_MS - since)
      }
    })

    return () => {
      unsubscribe()

      if (timer !== null) {
        window.clearTimeout(timer)
      }

      if (typingDeferTimer !== null) {
        window.clearTimeout(typingDeferTimer)
      }
    }
  }, [changeEventsAvailable, gatewayState])
}
