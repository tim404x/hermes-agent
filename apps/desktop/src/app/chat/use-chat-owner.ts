import { useStore } from '@nanostores/react'
import { useMemo } from 'react'

import { enrichSessionOwnerRoute, tileOwnerRoute } from '@/app/chat/session-tile-owner'
import { $primaryGatewayRoute } from '@/store/gateway-primary-route'
import { $activeGatewayProfile, $newChatRoute } from '@/store/profile'
import {
  $cronSessions,
  $messagingListServerVersion,
  $messagingSessions,
  $sessionOwnerHintsVersion,
  $sessions,
  $unlistedSessionOwnerRows,
  getSessionOwnerHints,
  knownSessionOwner,
  messagingListOwnerForOmittedProfile,
  sessionMatchesStoredId
} from '@/store/session'
import type { SessionOwnerRoute, SessionOwnerScope } from '@/store/session-request-router'
import { $sessionTiles, type SessionTile } from '@/store/session-states'
import type { SessionInfo } from '@/types/hermes'

const EMPTY_ROWS: readonly SessionInfo[] = []
const EMPTY_TILES: readonly SessionTile[] = []

export interface ChatOwner {
  /** True when multiple competing owners match the chat with no disambiguator. */
  ambiguous?: boolean
  /** The chat's list row, when a list has it. */
  row: SessionInfo | undefined
  /** The agent (profile) that owns the chat; undefined while an existing chat's owner is unknown. */
  profile: string | undefined
  /** The backend routing profile that serves the chat when `profile` is a display alias. */
  targetProfile?: string | undefined
  /** The connection that owns it (undefined: the ambient source). */
  connectionId: string | undefined
  /** Known by profile alone; `connectionId` is then only the primary shown for it. */
  profileOnly: boolean
}

/**
 * A chat's display owner as a matched pair: the route the user navigated to
 * outranks a resume hint, which may lag the open or name an older open of the
 * same id on another gateway. A hint supplies whichever half the route lacks.
 */
export function chatOwnerRoute(
  routeOwner: null | { connectionId: string; profile: string } | undefined,
  hintedOwner: SessionOwnerRoute | undefined
): Pick<ChatOwner, 'connectionId' | 'profile'> {
  return {
    connectionId: routeOwner?.connectionId ?? hintedOwner?.connectionId,
    profile: routeOwner?.profile ?? hintedOwner?.targetProfile ?? hintedOwner?.profile
  }
}

function untaggedPrimaryMatchesConnection(
  connectionId: string,
  primaryConnectionId: null | string,
  primaryMode: 'local' | 'remote' | null
): boolean {
  // Untagged rows/tiles belong to the primary gateway. Only admit them under an
  // explicit `connectionId` when the primary itself IS that connection — or,
  // before `$primaryGatewayRoute` has been populated, when targeting `'local'`.
  if (primaryConnectionId) {
    return primaryConnectionId === connectionId
  }

  return !primaryMode && connectionId === 'local'
}

function rowBelongsToConnection(
  row: Pick<SessionInfo, 'connection_id'>,
  connectionId: string,
  primaryConnectionId: null | string,
  primaryMode: 'local' | 'remote' | null
): boolean {
  const rowConnection = row.connection_id?.trim()

  if (!connectionId) {
    return !rowConnection
  }

  if (rowConnection) {
    return rowConnection === connectionId
  }

  return untaggedPrimaryMatchesConnection(connectionId, primaryConnectionId, primaryMode)
}

function routeMatchesConnection(
  route: SessionOwnerScope,
  connectionId: string,
  primaryConnectionId: null | string,
  primaryMode: 'local' | 'remote' | null
): boolean {
  if (!route) {
    return false
  }

  if (!connectionId) {
    return typeof route === 'string'
  }

  if (typeof route === 'string') {
    return untaggedPrimaryMatchesConnection(connectionId, primaryConnectionId, primaryMode)
  }

  return route.connectionId.trim() === connectionId
}

export function uniqueHintForConnection(sessionId: string, connectionId: string, _hintsVersion: number): SessionOwnerRoute | undefined {
  const matches = getSessionOwnerHints(sessionId).filter(hint => hint.connectionId.trim() === connectionId)

  return matches.length === 1 ? matches[0] : undefined
}

/** Resolve the chat's owner route as a plain helper taking `hintsVersion` explicitly so
 *  React Compiler includes `hintsVersion` in its memoization guard when hints mutate after mount. */
export function effectiveRowProfile(row: SessionInfo, scopedConnection?: string, _messagingServerVersion?: number): string {
  const explicit = row.profile?.trim()

  if (explicit) {
    return explicit
  }

  const served = messagingListOwnerForOmittedProfile(row)

  if (typeof served === 'string' && served.trim()) {
    return served.trim()
  }

  if (served && typeof served === 'object') {
    if (scopedConnection === undefined) {
      return served.profile.trim()
    }

    if (scopedConnection && served.connectionId.trim() === scopedConnection) {
      return served.profile.trim()
    }
  }

  return ''
}

function resolveChatOwnerRoute(
  sessionId: string,
  scopedTiles: readonly SessionTile[],
  rows: readonly SessionInfo[],
  scopedConnection: string | undefined,
  primaryConnectionId: null | string,
  primaryMode: 'local' | 'remote' | null,
  hintsVersion: number,
  messagingServerVersion: number
): { ambiguous?: boolean; profileOnly?: boolean; route: SessionOwnerScope; row: SessionInfo | undefined } {
  if (scopedConnection === undefined) {
    const matchingRows = rows.filter(session => sessionMatchesStoredId(session, sessionId))
    const exactRows = matchingRows.filter(session => session.id === sessionId)
    const preferredRows = exactRows.length > 0 ? exactRows : matchingRows
    const distinctOwners = new Set(
      preferredRows.map(
        session =>
          `${session.connection_id?.trim() || primaryConnectionId || ''}\0${effectiveRowProfile(session, undefined, messagingServerVersion) || 'default'}`
      )
    )
    const tileRoute = tileOwnerRoute(scopedTiles, EMPTY_ROWS, sessionId)

    if (!tileRoute && distinctOwners.size > 1) {
      const hints = getSessionOwnerHints(sessionId)

      if (hints.length === 1) {
        return { route: hints[0], row: undefined }
      }

      return { ambiguous: true, route: undefined, row: undefined }
    }

    if (!tileRoute && preferredRows.length === 0 && getSessionOwnerHints(sessionId).length > 1) {
      return { ambiguous: true, route: undefined, row: undefined }
    }

    const row = preferredRows[0]
    const route = tileOwnerRoute(scopedTiles, rows, sessionId) ?? knownSessionOwner(rows, sessionId)

    return { route, row }
  }

  const matchingRows = rows.filter(session => sessionMatchesStoredId(session, sessionId))
  const exactRows = matchingRows.filter(session => session.id === sessionId)
  const preferredRows = exactRows.length > 0 ? exactRows : matchingRows
  const distinctProfiles = new Set(
    preferredRows.map(session => effectiveRowProfile(session, scopedConnection, messagingServerVersion) || 'default')
  )
  const ambiguousRows = distinctProfiles.size > 1
  const row = ambiguousRows ? undefined : preferredRows[0]
  // When multiple profiles on the same connection share this storedId, omit the ambiguous rows
  // from the lookup so `knownSessionOwner` cannot arbitrarily pick row 0 ahead of a tile or hint.
  const lookupRows = ambiguousRows ? EMPTY_ROWS : preferredRows

  // Connectionless scoped lookup (`scopedConnection === ''`, e.g. a legacy remote
  // primary without a registry connectionId): only trust untagged primary rows and
  // string owners — never adopt a foreign registry gateway's bare-ID hint.
  if (scopedConnection === '') {
    const matchingTileProfile = scopedTiles.find(tile => tile.storedSessionId === sessionId)?.ownerProfile?.trim()

    if (matchingTileProfile) {
      return { route: matchingTileProfile, row }
    }

    if (ambiguousRows) {
      return { ambiguous: true, route: undefined, row: undefined }
    }

    if (row) {
      const rowProfile = effectiveRowProfile(row, '', messagingServerVersion)

      if (rowProfile) {
        return { route: rowProfile, row }
      }
    }

    const known = knownSessionOwner(lookupRows, sessionId)

    if (typeof known === 'string' && known.trim()) {
      return { route: known.trim(), row }
    }

    return { route: undefined, row }
  }

  const matchingTile = scopedTiles.find(tile => tile.storedSessionId === sessionId)
  const tileRoute = tileOwnerRoute(scopedTiles, EMPTY_ROWS, sessionId)

  if (
    matchingTile?.ownerRoute &&
    tileRoute &&
    routeMatchesConnection(tileRoute, scopedConnection, primaryConnectionId, primaryMode)
  ) {
    return { route: enrichSessionOwnerRoute(sessionId, tileRoute, hintsVersion), row }
  }

  // When a single unambiguous same-connection row matches, keep its profile ahead of any
  // unrelated hint on the same connection — only enrich it with a compatible alias hint.
  // Checking the row before `knownSessionOwner` also avoids `knownSessionOwner` treating
  // an absent `hint.targetProfile` as `'default'` and hijacking a `'default'` row.
  if (row && !ambiguousRows) {
    const rowConnection = row.connection_id?.trim()
    const rowProfile = effectiveRowProfile(row, scopedConnection, messagingServerVersion)

    if (rowConnection === scopedConnection) {
      return {
        route: enrichSessionOwnerRoute(
          sessionId,
          { connectionId: scopedConnection, profile: rowProfile || 'default' },
          hintsVersion
        ),
        row
      }
    }

    if (!rowConnection && rowProfile && untaggedPrimaryMatchesConnection(scopedConnection, primaryConnectionId, primaryMode)) {
      const primaryRow = { connectionId: scopedConnection, profile: rowProfile }
      const enriched = enrichSessionOwnerRoute(sessionId, primaryRow, hintsVersion)

      return {
        profileOnly: enriched === primaryRow,
        route: enriched?.targetProfile ? enriched : primaryRow,
        row
      }
    }
  }

  const sameConnHints = getSessionOwnerHints(sessionId).filter(hint => hint.connectionId.trim() === scopedConnection)
  const scopedHint = uniqueHintForConnection(sessionId, scopedConnection, hintsVersion)

  if (scopedHint) {
    return { route: scopedHint, row }
  }

  if (ambiguousRows || sameConnHints.length > 1) {
    return { ambiguous: true, route: undefined, row: undefined }
  }

  const known = knownSessionOwner(lookupRows, sessionId)

  if (known && routeMatchesConnection(known, scopedConnection, primaryConnectionId, primaryMode)) {
    return {
      route:
        typeof known === 'object'
          ? enrichSessionOwnerRoute(sessionId, known, hintsVersion)
          : { connectionId: scopedConnection, profile: known },
      row
    }
  }

  return { route: undefined, row }
}

/** Who owns a chat (or the draft when `sessionId` is null): the tile's own route, else the owner the
 *  lists know, else for a draft the agent pinned for it. An unresolved existing chat never borrows
 *  the ambient agent. When `scopeConnectionId` is supplied, the lookup stays strictly within that
 *  connection so a bare `sessionId` collision on another gateway cannot hijack ownership. */
export function useChatOwner(sessionId: null | string, scopeConnectionId?: string): ChatOwner {
  const tiles = useStore($sessionTiles)
  const profile = useStore($activeGatewayProfile)
  const primary = useStore($primaryGatewayRoute)
  // A draft belongs to the agent pinned for it (session.create reads the same route), which the
  // ambient profile only follows once that agent's backend is in front.
  const draft = useStore($newChatRoute)
  const hintsVersion = useStore($sessionOwnerHintsVersion)
  const messagingServerVersion = useStore($messagingListServerVersion)

  const sessions = useStore($sessions)
  const cronSessions = useStore($cronSessions)
  const messagingSessions = useStore($messagingSessions)
  const unlistedSessionOwnerRows = useStore($unlistedSessionOwnerRows)

  const scopedConnection = scopeConnectionId === undefined ? undefined : scopeConnectionId.trim()
  const primaryConnectionId = primary.connectionId?.trim() || (primary.mode === 'local' ? 'local' : null)
  const primaryMode = primary.mode

  const rows = useMemo(() => {
    if (!sessionId) {
      return EMPTY_ROWS
    }

    const listedRows = [...sessions, ...cronSessions, ...messagingSessions]
    // Match `ownerLookupSessionRows` / `withUnlistedOwnerStubs` in store/session.ts:
    // drop any unlisted draft stub shadowed by a real listed row id BEFORE filtering
    // by connection so a stale draft never resurfaces when the real row lives elsewhere.
    let effectiveRows = listedRows

    if (unlistedSessionOwnerRows.length) {
      const listedIds = new Set(listedRows.map(candidate => candidate.id))
      const liveStubs = unlistedSessionOwnerRows.filter((stub: SessionInfo) => !listedIds.has(stub.id))

      if (liveStubs.length) {
        effectiveRows = [...listedRows, ...liveStubs]
      }
    }

    return scopedConnection !== undefined
      ? effectiveRows.filter(candidate =>
          rowBelongsToConnection(candidate, scopedConnection, primaryConnectionId, primaryMode)
        )
      : effectiveRows
  }, [
    cronSessions,
    messagingSessions,
    primaryConnectionId,
    primaryMode,
    scopedConnection,
    sessionId,
    sessions,
    unlistedSessionOwnerRows
  ])

  const scopedTiles = useMemo(() => {
    if (!sessionId) {
      return EMPTY_TILES
    }

    return scopedConnection !== undefined
      ? tiles.filter(tile => {
          const tileConn = tile.ownerRoute?.connectionId?.trim()

          if (!scopedConnection) {
            return !tileConn
          }

          return tileConn
            ? tileConn === scopedConnection
            : untaggedPrimaryMatchesConnection(scopedConnection, primaryConnectionId, primaryMode)
        })
      : tiles
  }, [primaryConnectionId, primaryMode, scopedConnection, sessionId, tiles])

  const resolved = useMemo(
    () =>
      sessionId
        ? resolveChatOwnerRoute(
            sessionId,
            scopedTiles,
            rows,
            scopedConnection,
            primaryConnectionId,
            primaryMode,
            hintsVersion,
            messagingServerVersion
          )
        : { route: undefined, row: undefined },
    [hintsVersion, messagingServerVersion, primaryConnectionId, primaryMode, rows, scopedConnection, scopedTiles, sessionId]
  )

  const { ambiguous, route, row } = resolved

  const ownerProfile =
    typeof route === 'string' ? route : (route?.profile ?? (!sessionId ? (draft?.profile ?? profile) : undefined))

  const targetProfile =
    typeof route === 'string'
      ? route
      : (route?.targetProfile || route?.profile || (!sessionId ? (draft?.targetProfile || draft?.profile || profile) : undefined))

  const connectionId =
    route && typeof route === 'object'
      ? route.connectionId
      : sessionId
        ? ambiguous || (scopedConnection !== undefined && !route)
          ? undefined
          : (primary.connectionId ?? undefined)
        : (draft?.connectionId ?? undefined)

  return { ...(ambiguous ? { ambiguous: true } : {}), row, profile: ownerProfile, targetProfile, connectionId, profileOnly: resolved.profileOnly ?? (typeof route === 'string') }
}
