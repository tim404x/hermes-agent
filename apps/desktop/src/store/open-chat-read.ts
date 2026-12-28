/**
 * Keeps the chat in front of the user read on its gateway, so their other devices agree (#171466).
 *
 * Opening a chat stamps the shared watermark once (`clearUnreadOnOpen`). A reply that lands while the
 * chat is on screen moves past that stamp, and only this window knows it was seen. Focus alone does not
 * say so: the chat stays the focused one while a preview or a page covers its transcript.
 */
import { computed } from 'nanostores'

import { $routeOverlayOpen, $workspaceIsPage, routeSessionId, routeSessionOwnerFromHash } from '@/app/routes'
import { isPaneVisible } from '@/components/pane-shell/tree/store'
import type { SessionInfo } from '@/types/hermes'

import { primaryConnectionForProfile } from './gateway-shared-route'
import { mainChatShowing, visibleChatStores } from './presence-view'
import { $activeGatewayProfile, normalizeProfileKey } from './profile'
import {
  $connection,
  $cronSessions,
  $lastSessionOwnerHintMutation,
  $messagingSessions,
  $selectedStoredSessionId,
  $sessionResumeRequest,
  $sessionOwnerHintsVersion,
  $sessions,
  $unlistedSessionOwnerRows,
  getSessionOwnerHints,
  lineageAliases,
  ownerLookupSessionRows,
  sessionMatchesStoredId
} from './session'
import { $focusedSessionIsTile, $focusedStoredSessionId, TILE_PANE_PREFIX } from './session-focus'
import {
  hasAnyConfirmationHoldForConnection,
  onSessionOpenConfirmationReleased,
  peekSessionOpenConfirmation,
  type SessionOpenConfirmationScope
} from './session-open-confirmation'
import { $resumeVisit } from './session-resume-visit'
import { $sessionTiles, $workingSessionIds } from './session-states'
import {
  $hiddenChatRows,
  $listedRows,
  clearUnreadOnOpen,
  holdOpenReads,
  keepOpenChatRead,
  rowMatchesOwnerScope,
  type UnreadOwnerScope
} from './session-unread-remote'
import { isBrowserWindow, isHudWindow, isSecondaryWindow } from './windows'

type ReadSurface = 'primary' | 'tile'
type SessionOwnerRoute = ReturnType<typeof getSessionOwnerHints>[number]

interface NormalizedOwnerScope {
  connectionId?: string
  profile?: string
  targetProfile?: string
}

type ResolvedReadOwner =
  | { kind: 'ambiguous' }
  | { kind: 'ambient' }
  | { kind: 'scoped'; scope: NormalizedOwnerScope; fromHint?: boolean }

interface PendingOpenRead {
  id: string
  surface: ReadSurface
  /** Explicit/bound owner scope captured at open time, or null for ambient. */
  explicitScope: NormalizedOwnerScope | null
  seenHintKeys: Set<string>
  fromHint: boolean
}

interface ActiveSurfaceOwner {
  scope: NormalizedOwnerScope
  /** All serialized hint keys observed for THIS session while bound (at bind time or concurrently). */
  seenHintKeys: Set<string>
  /** True only when bound from a session hint (not an explicit caller override or row). */
  fromHint: boolean
  /** True only after the bound hint was explicitly removed via forget/clear (never silent LRU eviction). */
  boundHintClearedExplicitly?: boolean
}

const surfaceKeyFor = (surface: ReadSurface, id: string): string => `${surface}:${id}`
const MAX_OBSERVED_LINEAGE_KEYS = 512

/** Chats opened while something covered them or the window was away: read once their transcript shows. */
const opened = new Map<string, PendingOpenRead>()

/** One-shot opens deferred specifically because a preview confirmation hold was armed at open time. */
const deferredHeldOpens = new Map<string, PendingOpenRead>()

/** Bound scoped owner for the lifetime of an active surface (including held opens), so vanishing
 *  hints, unlisted stubs, or listed rows never downgrade a scoped surface to ambient. */
const activeSurfaceOwners = new Map<string, ActiveSurfaceOwner>()

/** Observed owner-scoped lineage groups so a partial refresh that drops `_lineage_ids` cannot
 *  bypass an active/latched confirmation hold on a lineage sibling. */
const observedLineageByOwner = new Map<string, Set<string>>()

function ambientConnectionId(): string {
  const connection = $connection.get()
  const explicit = (connection?.connectionId ?? '').trim()

  if (explicit) {
    return explicit
  }

  return connection?.mode === 'local' ? 'local' : ''
}

function provenConnectionForProfile(normalizedProfile: string): string | undefined {
  const primaryConn = primaryConnectionForProfile(normalizedProfile)

  if (primaryConn) {
    return primaryConn
  }

  const conn = $connection.get()
  const connId = (conn?.connectionId ?? '').trim() || (conn?.mode === 'local' ? 'local' : '')

  if (connId && normalizeProfileKey(conn?.profile) === normalizedProfile) {
    return connId
  }

  return undefined
}

function normalizeScope(scope?: UnreadOwnerScope | null): NormalizedOwnerScope | null {
  if (!scope) {
    return null
  }

  const connectionId = (scope.connectionId ?? '').trim() || undefined
  const profile = (scope.profile ?? '').trim() || undefined
  const targetProfile = (scope.targetProfile ?? '').trim() || undefined

  if (!connectionId && !profile && !targetProfile) {
    return null
  }

  return {
    ...(connectionId ? { connectionId } : {}),
    ...(profile ? { profile: normalizeProfileKey(profile) } : {}),
    ...(targetProfile ? { targetProfile: normalizeProfileKey(targetProfile) } : {})
  }
}

function effectiveTargetProfile(scope: NormalizedOwnerScope): string | undefined {
  return scope.targetProfile ?? scope.profile
}

function hintRouteKey(route: SessionOwnerRoute): string {
  return JSON.stringify([
    route.connectionId.trim(),
    normalizeProfileKey(route.profile),
    normalizeProfileKey(route.targetProfile?.trim() || route.profile)
  ])
}

function sessionHintKeys(id: string): Set<string> {
  return new Set(getSessionOwnerHints(id).map(hintRouteKey))
}

function scopeFromHint(hint: SessionOwnerRoute): NormalizedOwnerScope {
  const connectionId = hint.connectionId.trim()
  const profile = normalizeProfileKey(hint.profile)
  const targetProfile = normalizeProfileKey(hint.targetProfile?.trim() || hint.profile)

  return {
    ...(connectionId ? { connectionId } : {}),
    profile,
    targetProfile
  }
}

function readRows(): SessionInfo[] {
  return [...Object.values($hiddenChatRows.get()).flat(), ...ownerLookupSessionRows(), ...Object.values($listedRows.get()).flat()]
}

function allCandidateRows(id: string): SessionInfo[] {
  return readRows().filter(row => sessionMatchesStoredId(row, id))
}

// Only roster-published hidden chats can open by their registry alias. Listed rows still need an exact id.
function matchesOpenId(row: SessionInfo, id: string): boolean {
  return row.id === id || (sessionMatchesStoredId(row, id) && Object.values($hiddenChatRows.get()).some(rows => rows.includes(row)))
}

function hasAmbiguousConnections(rows: readonly SessionInfo[]): boolean {
  const connections = new Set(rows.map(row => (row.connection_id ?? '').trim()))

  return connections.size > 1
}

function lineageOwnerPrefix(scope: NormalizedOwnerScope | null, row?: SessionInfo): string {
  const conn = scope?.connectionId ?? ((row?.connection_id ?? '').trim() || ambientConnectionId())
  const profile =
    (scope ? effectiveTargetProfile(scope) : undefined) ??
    normalizeProfileKey(row?.profile ?? $activeGatewayProfile.get())

  return JSON.stringify([conn, profile])
}

function recordObservedLineage(ownerPrefix: string, ids: Iterable<string>): void {
  const cleaned = [...ids].map(item => item.trim()).filter(Boolean)

  if (cleaned.length < 2) {
    return
  }

  const merged = new Set<string>(cleaned)

  for (const member of cleaned) {
    const existing = observedLineageByOwner.get(`${ownerPrefix}::${member}`)

    if (existing) {
      for (const item of existing) {
        merged.add(item)
      }
    }
  }

  for (const member of merged) {
    const key = `${ownerPrefix}::${member}`
    observedLineageByOwner.delete(key)
    observedLineageByOwner.set(key, merged)
  }

  while (observedLineageByOwner.size > MAX_OBSERVED_LINEAGE_KEYS) {
    const oldest = observedLineageByOwner.keys().next().value

    if (oldest === undefined) {
      break
    }

    observedLineageByOwner.delete(oldest)
  }
}

function resolveTileReadOwner(id: string): ResolvedReadOwner {
  const tile = $sessionTiles.get().find(candidate => candidate.storedSessionId === id)

  // Focused tile disappeared from $sessionTiles while its pane is still active:
  // fail closed rather than reinterpreting the tile as a primary selection.
  if (!tile) {
    return { kind: 'ambiguous' }
  }

  if (tile.ownerRoute) {
    const scope = normalizeScope({
      connectionId: tile.ownerRoute.connectionId,
      profile: tile.ownerRoute.profile,
      targetProfile: tile.ownerRoute.targetProfile?.trim() || tile.ownerRoute.profile
    })

    if (scope) {
      return { kind: 'scoped', scope }
    }
  }

  const tileProfile = (tile.ownerProfile ?? '').trim()

  if (!tileProfile) {
    return { kind: 'ambiguous' }
  }

  const normalizedProfile = normalizeProfileKey(tileProfile)
  const matchingHints = getSessionOwnerHints(id).filter(
    hint =>
      normalizeProfileKey(hint.targetProfile?.trim() || hint.profile) === normalizedProfile ||
      normalizeProfileKey(hint.profile) === normalizedProfile
  )

  if (matchingHints.length === 1) {
    return { fromHint: true, kind: 'scoped', scope: scopeFromHint(matchingHints[0]) }
  }

  if (matchingHints.length > 1) {
    return { kind: 'ambiguous' }
  }

  const provenConnection = provenConnectionForProfile(normalizedProfile)

  if (provenConnection) {
    return {
      kind: 'scoped',
      scope: { connectionId: provenConnection, profile: normalizedProfile, targetProfile: normalizedProfile }
    }
  }

  const sameProfileRows = allCandidateRows(id).filter(row => normalizeProfileKey(row.profile) === normalizedProfile)

  // A legacy profile-only tile with no proven connection must never adopt a
  // connection-tagged row from another gateway.
  if (sameProfileRows.some(row => Boolean((row.connection_id ?? '').trim()))) {
    return { kind: 'ambiguous' }
  }

  return {
    kind: 'scoped',
    scope: { profile: normalizedProfile, targetProfile: normalizedProfile }
  }
}

function resolvePrimaryReadOwner(id: string, { ignoreListedAmbiguity = false } = {}): ResolvedReadOwner {
  const route = openedRoute(id)
  if (route) {
    return { fromHint: true, kind: 'scoped', scope: scopeFromHint(route) }
  }
  const hints = getSessionOwnerHints(id)

  if (hints.length > 1) {
    return { kind: 'ambiguous' }
  }

  if (hints.length === 1) {
    return { fromHint: true, kind: 'scoped', scope: scopeFromHint(hints[0]) }
  }

  const unlisted = $unlistedSessionOwnerRows.get().filter(row => sessionMatchesStoredId(row, id))

  if (unlisted.length > 0) {
    const distinct = new Map<string, NormalizedOwnerScope>()

    for (const row of unlisted) {
      const connectionId = (row.connection_id ?? '').trim() || undefined
      const profile = normalizeProfileKey(row.profile)
      distinct.set(JSON.stringify([connectionId ?? '', profile]), {
        ...(connectionId ? { connectionId } : {}),
        profile,
        targetProfile: profile
      })
    }

    if (distinct.size > 1) {
      return { kind: 'ambiguous' }
    }

    const only = [...distinct.values()][0]

    if (only) {
      if (!only.connectionId) {
        const targetProfile = effectiveTargetProfile(only) ?? 'default'
        const provenConnection = provenConnectionForProfile(targetProfile)

        if (provenConnection) {
          return {
            kind: 'scoped',
            scope: { connectionId: provenConnection, profile: targetProfile, targetProfile }
          }
        }

        const loaded = allCandidateRows(id).filter(row => normalizeProfileKey(row.profile) === targetProfile)

        // An untagged unlisted stub with no proven connection must never adopt a
        // connection-tagged row from another gateway.
        if (loaded.some(row => Boolean((row.connection_id ?? '').trim()))) {
          return { kind: 'ambiguous' }
        }
      }

      return { kind: 'scoped', scope: only }
    }
  }

  const rows = allCandidateRows(id)

  if (!ignoreListedAmbiguity && hasAmbiguousConnections(rows)) {
    return { kind: 'ambiguous' }
  }

  if (!ignoreListedAmbiguity && rows.length > 0) {
    const connections = [...new Set(rows.map(row => (row.connection_id ?? '').trim()))]

    if (connections.length === 1 && connections[0]) {
      const connectionId = connections[0]
      const profiles = [...new Set(rows.map(row => normalizeProfileKey(row.profile)))]

      if (profiles.length === 1) {
        return {
          kind: 'scoped',
          scope: { connectionId, profile: profiles[0], targetProfile: profiles[0] }
        }
      }

      const activeProfile = normalizeProfileKey($activeGatewayProfile.get())

      if (profiles.includes(activeProfile)) {
        return {
          kind: 'scoped',
          scope: { connectionId, profile: activeProfile, targetProfile: activeProfile }
        }
      }

      return { kind: 'ambiguous' }
    }
  }

  return { kind: 'ambient' }
}

function resolveLiveReadOwner(
  id: string,
  surface: ReadSurface,
  options?: { ignoreListedAmbiguity?: boolean }
): ResolvedReadOwner {
  return surface === 'tile' ? resolveTileReadOwner(id) : resolvePrimaryReadOwner(id, options)
}

function scopesCompatible(a: NormalizedOwnerScope, b: NormalizedOwnerScope): boolean {
  if (a.connectionId && b.connectionId && a.connectionId !== b.connectionId) {
    return false
  }

  const profileA = effectiveTargetProfile(a)
  const profileB = effectiveTargetProfile(b)

  if (profileA && profileB && profileA !== profileB) {
    return false
  }

  return true
}

function mergeScopes(primary: NormalizedOwnerScope, secondary: NormalizedOwnerScope): NormalizedOwnerScope {
  const connectionId = primary.connectionId ?? secondary.connectionId
  const targetProfile = effectiveTargetProfile(primary) ?? effectiveTargetProfile(secondary)
  const profile = primary.profile ?? secondary.profile ?? targetProfile

  return {
    ...(connectionId ? { connectionId } : {}),
    ...(profile ? { profile } : {}),
    ...(targetProfile ? { targetProfile } : {})
  }
}

function isAuthoritativeHintReplacement(
  id: string,
  bound: ActiveSurfaceOwner,
  liveScope: NormalizedOwnerScope
): boolean {
  if (!bound.fromHint || !bound.boundHintClearedExplicitly) {
    return false
  }

  if (isReadConfirmationHeld(id, bound.scope)) {
    return false
  }

  const mutation = $lastSessionOwnerHintMutation.get()

  // Only an explicit `setSessionOwnerHint` for THIS session after an explicit clear/forget
  // (and never an LRU eviction of the bound hint) can replace the bound owner.
  if (mutation?.kind !== 'set' || mutation.sessionId !== id || mutation.evictedSameSession) {
    return false
  }

  const hints = getSessionOwnerHints(id)

  if (hints.length !== 1) {
    return false
  }

  const soleHint = hints[0]
  const soleKey = hintRouteKey(soleHint)

  // Never adopt a hint that was already present at bind time or concurrently with the bound owner.
  if (bound.seenHintKeys.has(soleKey)) {
    return false
  }

  return scopesCompatible(liveScope, scopeFromHint(soleHint))
}

function narrowConnectionOnlyScope(id: string, scope: NormalizedOwnerScope): ResolvedReadOwner {
  if (effectiveTargetProfile(scope) || !scope.connectionId) {
    return { kind: 'scoped', scope }
  }

  const matching = allCandidateRows(id).filter(row => rowMatchesOwnerScope(row, scope))

  if (matching.length === 0) {
    const connHints = getSessionOwnerHints(id).filter(hint => hint.connectionId.trim() === scope.connectionId)
    const hintProfiles = [
      ...new Set(connHints.map(hint => normalizeProfileKey(hint.targetProfile?.trim() || hint.profile)))
    ]

    if (hintProfiles.length === 1) {
      return {
        kind: 'scoped',
        scope: { connectionId: scope.connectionId, profile: hintProfiles[0], targetProfile: hintProfiles[0] }
      }
    }

    if (hintProfiles.length > 1) {
      return { kind: 'ambiguous' }
    }

    return { kind: 'scoped', scope }
  }

  // If only one profile exists on this connection (even while held), bind immediately to
  // that profile so a later row for another profile on the same connection cannot hijack it.
  const allProfiles = [...new Set(matching.map(row => normalizeProfileKey(row.profile)))]

  if (allProfiles.length === 1) {
    const onlyProfile = allProfiles[0]

    return {
      kind: 'scoped',
      scope: { connectionId: scope.connectionId, profile: onlyProfile, targetProfile: onlyProfile }
    }
  }

  const unheldProfiles = new Set<string>()

  for (const row of matching) {
    const rowProfile = normalizeProfileKey(row.profile)
    const rowScope: NormalizedOwnerScope = {
      connectionId: scope.connectionId,
      profile: rowProfile,
      targetProfile: rowProfile
    }

    if (!isReadConfirmationHeld(id, rowScope, row)) {
      unheldProfiles.add(rowProfile)
    }
  }

  if (unheldProfiles.size === 1) {
    const onlyProfile = [...unheldProfiles][0]

    return {
      kind: 'scoped',
      scope: { connectionId: scope.connectionId, profile: onlyProfile, targetProfile: onlyProfile }
    }
  }

  // Multiple profiles share the same id on one connection with a connection-only scope:
  // fail closed rather than sweeping every profile or leaving the scope unnarrowed.
  return { kind: 'ambiguous' }
}

function combineBoundAndLiveOwner(
  id: string,
  surface: ReadSurface,
  bound: ActiveSurfaceOwner | undefined
): ResolvedReadOwner {
  const live = resolveLiveReadOwner(id, surface, { ignoreListedAmbiguity: Boolean(bound?.scope.connectionId) })

  if (live.kind === 'ambiguous') {
    return { kind: 'ambiguous' }
  }

  let combined: ResolvedReadOwner

  if (bound && live.kind === 'scoped') {
    if (scopesCompatible(bound.scope, live.scope)) {
      combined = {
        fromHint: Boolean(bound.fromHint || live.fromHint),
        kind: 'scoped',
        scope: mergeScopes(bound.scope, live.scope)
      }
    } else {
      return { kind: 'ambiguous' }
    }
  } else if (bound) {
    // Retain the bound scoped owner even if hints, unlisted stubs, or listed rows disappear:
    // never downgrade a scoped surface to ambient.
    combined = { fromHint: bound.fromHint, kind: 'scoped', scope: bound.scope }
  } else {
    combined = live
  }

  if (combined.kind === 'scoped') {
    const narrowed = narrowConnectionOnlyScope(id, combined.scope)

    if (narrowed.kind !== 'scoped') {
      return narrowed
    }

    return { fromHint: combined.fromHint, kind: 'scoped', scope: narrowed.scope }
  }

  return combined
}

function confirmationScopesFor(
  scope: NormalizedOwnerScope | null,
  row?: SessionInfo
): SessionOpenConfirmationScope[] {
  const scopes: SessionOpenConfirmationScope[] = []
  const seen = new Set<string>()

  const push = (connectionId: string, profile: string) => {
    const normalizedProfile = normalizeProfileKey(profile)
    const key = JSON.stringify([connectionId, normalizedProfile])

    if (!seen.has(key)) {
      seen.add(key)
      scopes.push({ connectionId, profile: normalizedProfile, targetProfile: normalizedProfile })
    }
  }

  if (scope) {
    const rowConn = (row?.connection_id ?? '').trim()
    const conn = scope.connectionId ?? (rowConn || ambientConnectionId())
    const target = effectiveTargetProfile(scope) ?? normalizeProfileKey(row?.profile ?? $activeGatewayProfile.get())
    push(conn, target)

    if (!scope.connectionId && rowConn) {
      push(ambientConnectionId(), target)
    }

    return scopes
  }

  const ambientConn = ambientConnectionId()

  if (row) {
    const rowConn = (row.connection_id ?? '').trim()
    push(rowConn || ambientConn, normalizeProfileKey(row.profile))

    if (rowConn) {
      return scopes
    }
  }

  push(ambientConn, normalizeProfileKey($activeGatewayProfile.get()))

  const connProfile = ($connection.get()?.profile ?? '').trim()

  if (connProfile) {
    push(ambientConn, connProfile)
  }

  return scopes
}

function lineageIdsForConfirmation(id: string, scope: NormalizedOwnerScope | null, row?: SessionInfo): string[] {
  const ids = new Set<string>([id])
  const ownerPrefix = lineageOwnerPrefix(scope, row)
  const addRow = (candidate: SessionInfo) => {
    const group = new Set<string>()

    if (candidate.id) {
      ids.add(candidate.id)
      group.add(candidate.id)
    }

    if (candidate._lineage_root_id) {
      ids.add(candidate._lineage_root_id)
      group.add(candidate._lineage_root_id)
    }

    for (const alias of candidate._lineage_ids ?? []) {
      if (alias) {
        ids.add(alias)
        group.add(alias)
      }
    }

    recordObservedLineage(ownerPrefix, group)
  }

  if (row) {
    addRow(row)
  }

  const allRows = readRows()
  const ownerRows = scope ? allRows.filter(candidate => rowMatchesOwnerScope(candidate, scope)) : allRows

  for (const candidate of ownerRows) {
    if (sessionMatchesStoredId(candidate, id) || (row && sessionMatchesStoredId(candidate, row.id))) {
      addRow(candidate)
    }
  }

  for (const alias of lineageAliases(id, ownerRows)) {
    if (alias) {
      ids.add(alias)
    }
  }

  if (row && row.id !== id) {
    for (const alias of lineageAliases(row.id, ownerRows)) {
      if (alias) {
        ids.add(alias)
      }
    }
  }

  recordObservedLineage(ownerPrefix, ids)

  // Re-include any previously observed lineage aliases for this owner so a partial
  // refresh that drops `_lineage_ids` cannot bypass an active sibling hold.
  for (const member of [...ids]) {
    const observed = observedLineageByOwner.get(`${ownerPrefix}::${member}`)

    if (observed) {
      for (const alias of observed) {
        ids.add(alias)
      }
    }
  }

  return [...ids]
}

function isReadConfirmationHeld(id: string, scope: NormalizedOwnerScope | null, row?: SessionInfo): boolean {
  const ids = lineageIdsForConfirmation(id, scope, row)
  const scopes = confirmationScopesFor(scope, row)

  for (const candidateId of ids) {
    if (scope?.connectionId && !effectiveTargetProfile(scope) && !row) {
      if (hasAnyConfirmationHoldForConnection(candidateId, scope.connectionId)) {
        return true
      }
    }

    for (const holdScope of scopes) {
      const verdict = peekSessionOpenConfirmation(candidateId, holdScope)

      if (!verdict) {
        continue
      }

      if (verdict === 'pending' || verdict.status === 'failed') {
        return true
      }

      if (verdict.status === 'redirected') {
        // The redirected old preview itself stays blocked forever. A sibling alias in
        // the lineage only unblocks the exact confirmed destination tip when that tip
        // itself is the active target.
        if (candidateId === id || candidateId === row?.id) {
          return true
        }

        if (verdict.sessionId !== id || (row && verdict.sessionId !== row.id)) {
          return true
        }
      }
    }
  }

  return false
}

/** Resolve an SDK confirmed-read owner scope: narrows connection-only scopes using the
 *  unique matching row or persisted owner hint on that connection, and fails closed when
 *  multiple profiles on that connection match the same id. */
export function resolveConfirmedReadOwner(
  storedSessionId: string,
  owner?: UnreadOwnerScope | null
): 'blocked' | UnreadOwnerScope | null | undefined {
  const normalized = normalizeScope(owner)

  if (!normalized || !normalized.connectionId || effectiveTargetProfile(normalized)) {
    return owner
  }

  const matchingRows = allCandidateRows(storedSessionId).filter(row => rowMatchesOwnerScope(row, normalized))
  const matchingHints = getSessionOwnerHints(storedSessionId).filter(
    hint => hint.connectionId.trim() === normalized.connectionId
  )
  const distinctProfiles = new Set<string>([
    ...matchingRows.map(row => normalizeProfileKey(row.profile)),
    ...matchingHints.map(hint => normalizeProfileKey(hint.targetProfile?.trim() || hint.profile))
  ])

  if (distinctProfiles.size > 1) {
    return 'blocked'
  }

  if (distinctProfiles.size === 1) {
    const onlyProfile = [...distinctProfiles][0]

    return {
      connectionId: normalized.connectionId,
      profile: onlyProfile,
      targetProfile: onlyProfile
    }
  }

  return owner
}

/** Shared write-boundary confirmation guard (used by SDK `markSessionReadConfirmed` as well as the
 *  open-chat watcher): validates exact row/connection/profile + owner-scoped lineage holds and fails
 *  closed on ambiguous connection-only scopes. */
export function isReadConfirmationHeldForWrite(storedSessionId: string, owner?: UnreadOwnerScope | null): boolean {
  const resolved = resolveConfirmedReadOwner(storedSessionId, owner)

  if (resolved === 'blocked') {
    return true
  }

  const normalized = normalizeScope(resolved)
  const matchingRows = allCandidateRows(storedSessionId).filter(row =>
    normalized ? rowMatchesOwnerScope(row, normalized) : true
  )

  if (isReadConfirmationHeld(storedSessionId, normalized)) {
    return true
  }

  return matchingRows.some(row => isReadConfirmationHeld(storedSessionId, normalized, row))
}

function canReadRow(row: SessionInfo, id: string, resolved: ResolvedReadOwner): boolean {
  if (!sessionMatchesStoredId(row, id) || resolved.kind === 'ambiguous') {
    return false
  }

  if (resolved.kind === 'scoped') {
    return rowMatchesOwnerScope(row, resolved.scope) && !isReadConfirmationHeld(id, resolved.scope, row)
  }

  const candidates = allCandidateRows(id)
  const distinctProfiles = new Set(candidates.map(candidate => normalizeProfileKey(candidate.profile)))

  if (distinctProfiles.size > 1 && normalizeProfileKey(row.profile) !== normalizeProfileKey($activeGatewayProfile.get())) {
    return false
  }

  return !isReadConfirmationHeld(id, null, row)
}

function activeSurfaceKeys(): Set<string> {
  const keys = new Set<string>()
  const selected = $selectedStoredSessionId.get()
  const focused = $focusedStoredSessionId.get()
  const focusedIsTile = $focusedSessionIsTile.get()

  if (selected) {
    keys.add(surfaceKeyFor('primary', selected))
  }

  if (focused) {
    keys.add(surfaceKeyFor(focusedIsTile ? 'tile' : 'primary', focused))
  }

  return keys
}

function pruneInactiveSurfaces(): void {
  const active = activeSurfaceKeys()

  for (const key of [...opened.keys()]) {
    if (!active.has(key)) {
      opened.delete(key)
    }
  }

  for (const key of [...deferredHeldOpens.keys()]) {
    if (!active.has(key)) {
      deferredHeldOpens.delete(key)
    }
  }

  for (const key of [...activeSurfaceOwners.keys()]) {
    if (!active.has(key)) {
      activeSurfaceOwners.delete(key)
    }
  }
}

function revalidatePendingOpen(
  pending: PendingOpenRead
): { status: 'rejected' } | { status: 'held'; resolved: ResolvedReadOwner } | { status: 'allowed'; resolved: ResolvedReadOwner } {
  const bound: ActiveSurfaceOwner | undefined = pending.explicitScope
    ? { fromHint: pending.fromHint, seenHintKeys: pending.seenHintKeys, scope: pending.explicitScope }
    : activeSurfaceOwners.get(surfaceKeyFor(pending.surface, pending.id))
  const effective = combineBoundAndLiveOwner(pending.id, pending.surface, bound)

  if (effective.kind === 'ambiguous') {
    return { status: 'rejected' }
  }

  const scope = effective.kind === 'scoped' ? effective.scope : null

  if (isReadConfirmationHeld(pending.id, scope)) {
    return { resolved: effective, status: 'held' }
  }

  const matchingRows = allCandidateRows(pending.id).filter(row =>
    matchesOpenId(row, pending.id) && (effective.kind === 'scoped' ? rowMatchesOwnerScope(row, effective.scope) : true)
  )

  if (
    matchingRows.length > 0 &&
    matchingRows.every(row => isReadConfirmationHeld(pending.id, scope, row))
  ) {
    return { resolved: effective, status: 'held' }
  }

  return { resolved: effective, status: 'allowed' }
}

/** Whether the transcript is on screen in this window. HUD draws its chat without the pane tree. */
function transcriptShowing(id: null | string): boolean {
  if (!id || $routeOverlayOpen.get()) {
    return false
  }

  return (
    isHudWindow() ||
    isPaneVisible(`${TILE_PANE_PREFIX}${id}`) ||
    (id === $selectedStoredSessionId.get() && !$workspaceIsPage.get() && mainChatShowing())
  )
}

/** The owner main opened *id* for, as use-route-resume picks it: the request that opened it, else the
 *  address. A request outlives its visit, so after Back it can still name another agent's same-id chat. */
function openedRoute(id: string) {
  const request = $sessionResumeRequest.get()
  const current = request?.sessionId === id && request.sequence > $resumeVisit.get().expiredSequence
  const routed = routeSessionId(window.location.hash.replace(/^#/, '')) === id

  return (current ? request.ownerRoute : undefined) ?? (routed ? routeSessionOwnerFromHash() : undefined)
}

const windowInFront = () => document.visibilityState === 'visible' && document.hasFocus()

/** Whether the chat *id* is in front of the user: this window is visible and focused, and nothing covers
 *  its transcript. The one rule for "seen" — the reads below, and a plugin's dot for a chat no list shows. */
export function chatInView(id: null | string): boolean {
  return windowInFront() && transcriptShowing(id)
}

/** The layout changes with every drag; only a transcript coming into or out of view matters. */
const $transcriptsShowing = computed(
  [$focusedStoredSessionId, $selectedStoredSessionId, $workspaceIsPage, $routeOverlayOpen, ...visibleChatStores()],
  (focused, selected) => `${transcriptShowing(focused)}:${transcriptShowing(selected)}`
)

/** Call *listener* whenever `chatInView` may answer differently. Returns the unsubscribe. */
export function listenChatInView(listener: () => void): () => void {
  const stop = $transcriptsShowing.listen(listener)
  window.addEventListener('focus', listener)
  window.addEventListener('blur', listener)
  document.addEventListener('visibilitychange', listener)

  return () => {
    stop()
    window.removeEventListener('focus', listener)
    window.removeEventListener('blur', listener)
    document.removeEventListener('visibilitychange', listener)
  }
}

function surfaceShowing(surface: ReadSurface, id: null | string): boolean {
  if (!id || $routeOverlayOpen.get()) {
    return false
  }

  if (surface === 'tile') {
    return isHudWindow() || isPaneVisible(`${TILE_PANE_PREFIX}${id}`)
  }

  return isHudWindow() || (id === $selectedStoredSessionId.get() && !$workspaceIsPage.get() && mainChatShowing())
}

/** Only a window in front of the user reads for the other devices: a reply that lands while they are
 *  away from this one stays unread on their phone. */
function readChatsInView(): void {
  pruneInactiveSurfaces()

  if (!windowInFront()) {
    return
  }

  for (const [key, pending] of [...opened]) {
    if (!surfaceShowing(pending.surface, pending.id)) {
      continue
    }

    opened.delete(key)
    const validated = revalidatePendingOpen(pending)

    if (validated.status === 'rejected') {
      continue
    }

    if (validated.status === 'held') {
      deferredHeldOpens.set(key, {
        ...pending,
        explicitScope: validated.resolved.kind === 'scoped' ? validated.resolved.scope : pending.explicitScope
      })
      continue
    }

    const { resolved } = validated

    if (resolved.kind === 'scoped') {
      const candidate = allCandidateRows(pending.id).find(
        row => matchesOpenId(row, pending.id) && canReadRow(row, pending.id, resolved)
      )

      if (candidate) {
        const exactConnectionId = resolved.scope.connectionId || (candidate.connection_id ?? '').trim() || undefined
        const exactProfile =
          resolved.scope.targetProfile || resolved.scope.profile || normalizeProfileKey(candidate.profile)
        const exactScope: NormalizedOwnerScope = {
          ...(exactConnectionId ? { connectionId: exactConnectionId } : {}),
          profile: exactProfile,
          targetProfile: exactProfile
        }
        // Pin the exact validated row owner so continuing reads never widen back to another profile.
        const prior = activeSurfaceOwners.get(key)
        activeSurfaceOwners.set(key, {
          boundHintClearedExplicitly: prior?.boundHintClearedExplicitly,
          fromHint: prior?.fromHint ?? pending.fromHint,
          seenHintKeys: prior?.seenHintKeys ?? pending.seenHintKeys,
          scope: exactScope
        })
        void clearUnreadOnOpen(pending.id, exactScope)
      }
    } else {
      void clearUnreadOnOpen(pending.id, row => canReadRow(row, pending.id, resolved))
    }
  }

  const focused = $focusedStoredSessionId.get()
  const focusedSurface: ReadSurface = $focusedSessionIsTile.get() ? 'tile' : 'primary'

  if (!focused || !surfaceShowing(focusedSurface, focused)) {
    return
  }

  const focusedKey = surfaceKeyFor(focusedSurface, focused)
  const existingBound = activeSurfaceOwners.get(focusedKey)
  const focusedOwner = combineBoundAndLiveOwner(focused, focusedSurface, existingBound)

  if (focusedOwner.kind === 'ambiguous') {
    return
  }

  if (focusedOwner.kind === 'scoped') {
    activeSurfaceOwners.set(focusedKey, {
      boundHintClearedExplicitly: existingBound?.boundHintClearedExplicitly,
      fromHint: existingBound?.fromHint ?? Boolean(focusedOwner.fromHint),
      seenHintKeys: existingBound?.seenHintKeys ?? sessionHintKeys(focused),
      scope: focusedOwner.scope
    })
  }

  if (isReadConfirmationHeld(focused, focusedOwner.kind === 'scoped' ? focusedOwner.scope : null)) {
    return
  }

  keepOpenChatRead(
    row =>
      canReadRow(row, focused, focusedOwner) &&
      // A running turn stores a message per step: one write when it ends covers them.
      !$workingSessionIds.get().some(working => sessionMatchesStoredId(row, working))
  )
}

function bindAndOpenSurface(
  id: null | string,
  surface: ReadSurface,
  ownerScope?: UnreadOwnerScope | null,
  fromFocus = false
): void {
  pruneInactiveSurfaces()

  if (!id) {
    return
  }

  const key = surfaceKeyFor(surface, id)
  const seenHintKeys = sessionHintKeys(id)
  const passedScope = normalizeScope(ownerScope)
  const hints = getSessionOwnerHints(id)
  const passedMatchesSoleHint =
    Boolean(passedScope) &&
    hints.length === 1 &&
    scopesCompatible(passedScope!, scopeFromHint(hints[0]))

  if (passedScope) {
    activeSurfaceOwners.set(key, {
      fromHint: passedMatchesSoleHint,
      seenHintKeys,
      scope: passedScope
    })
  }

  const existingBound = activeSurfaceOwners.get(key)
  const combined = combineBoundAndLiveOwner(id, surface, existingBound)

  if (combined.kind === 'ambiguous') {
    opened.delete(key)
    deferredHeldOpens.delete(key)

    return
  }

  const effectiveScope = combined.kind === 'scoped' ? combined.scope : null
  const fromHint = existingBound?.fromHint ?? Boolean(combined.kind === 'scoped' && combined.fromHint)

  if (effectiveScope) {
    activeSurfaceOwners.set(key, {
      boundHintClearedExplicitly: existingBound?.boundHintClearedExplicitly,
      fromHint,
      seenHintKeys: existingBound?.seenHintKeys ?? seenHintKeys,
      scope: effectiveScope
    })
  }

  const matchingRows = allCandidateRows(id).filter(row =>
    matchesOpenId(row, id) && (effectiveScope ? rowMatchesOwnerScope(row, effectiveScope) : true)
  )
  const held =
    isReadConfirmationHeld(id, effectiveScope) ||
    (matchingRows.length > 0 && matchingRows.every(row => isReadConfirmationHeld(id, effectiveScope, row)))

  if (held) {
    opened.delete(key)
    deferredHeldOpens.set(key, {
      explicitScope: effectiveScope,
      fromHint,
      seenHintKeys: existingBound?.seenHintKeys ?? seenHintKeys,
      id,
      surface
    })

    return
  }

  deferredHeldOpens.delete(key)

  const existingPending = opened.get(key)

  if (fromFocus && existingPending?.explicitScope && !effectiveScope) {
    readChatsInView()

    return
  }

  opened.set(key, {
    explicitScope: effectiveScope,
    fromHint,
    seenHintKeys: existingBound?.seenHintKeys ?? seenHintKeys,
    id,
    surface
  })
  readChatsInView()
}

function onOwnerHintsChanged(): void {
  pruneInactiveSurfaces()
  const selected = $selectedStoredSessionId.get()

  if (selected) {
    const key = surfaceKeyFor('primary', selected)
    const existing = activeSurfaceOwners.get(key)
    const live = resolvePrimaryReadOwner(selected)

    // Authoritative replacement of a primary surface's unique owner hint:
    // discard stale pending reads for the old owner and establish the new owner.
    if (
      existing &&
      live.kind === 'scoped' &&
      !scopesCompatible(existing.scope, live.scope) &&
      isAuthoritativeHintReplacement(selected, existing, live.scope)
    ) {
      const pending = opened.get(key) ?? deferredHeldOpens.get(key)
      opened.delete(key)
      deferredHeldOpens.delete(key)
      activeSurfaceOwners.set(key, {
        fromHint: true,
        seenHintKeys: sessionHintKeys(selected),
        scope: live.scope
      })

      if (pending) {
        bindAndOpenSurface(selected, 'primary', live.scope, false)

        return
      }
    } else if (existing) {
      const mutation = $lastSessionOwnerHintMutation.get()
      const currentHints = getSessionOwnerHints(selected)
      const stillHasBoundHint = currentHints.some(hint => scopesCompatible(existing.scope, scopeFromHint(hint)))

      if (
        !stillHasBoundHint &&
        (mutation?.kind === 'clear' ||
          mutation?.kind === 'forget_connection' ||
          (mutation?.kind === 'forget_session' && mutation.sessionId === selected))
      ) {
        existing.boundHintClearedExplicitly = true
      }

      // Record every concurrently observed hint key so a conflicting hint added
      // while the bound owner is alive can never masquerade as a replacement after LRU eviction.
      for (const hintKey of sessionHintKeys(selected)) {
        existing.seenHintKeys.add(hintKey)
      }
    }
  }

  readChatsInView()
}

function onConfirmationReleased(): void {
  pruneInactiveSurfaces()

  for (const [key, pending] of [...deferredHeldOpens]) {
    const validated = revalidatePendingOpen(pending)

    if (validated.status !== 'allowed') {
      continue
    }

    deferredHeldOpens.delete(key)
    const scope = validated.resolved.kind === 'scoped' ? validated.resolved.scope : null
    opened.set(key, { ...pending, explicitScope: scope })
  }

  readChatsInView()
}

function onSelectedSessionChanged(id: null | string): void {
  pruneInactiveSurfaces()

  if (!id) {
    return
  }

  // Capture the surface's bound owner immediately (even if a confirmation hold is
  // armed so `session.ts` skips `readOpenedChat`).
  const key = surfaceKeyFor('primary', id)
  const live = resolvePrimaryReadOwner(id)

  if (live.kind === 'scoped' && !activeSurfaceOwners.has(key)) {
    activeSurfaceOwners.set(key, {
      fromHint: Boolean(live.fromHint),
      seenHintKeys: sessionHintKeys(id),
      scope: live.scope
    })
  }
}

function openFocusedChat(id: null | string): void {
  const surface: ReadSurface = $focusedSessionIsTile.get() ? 'tile' : 'primary'
  bindAndOpenSurface(id, surface, undefined, true)
}

/** Call once per window. One window writes, as with the persisted unread records (session-unread.ts). */
export function watchOpenChatRead(): void {
  if (isSecondaryWindow() || isBrowserWindow()) {
    return
  }

  for (const rows of [$sessions, $cronSessions, $messagingSessions]) {
    rows.listen(readChatsInView)
  }

  $listedRows.listen(readChatsInView)
  $hiddenChatRows.listen(readChatsInView)
  $sessionTiles.listen(readChatsInView)
  $unlistedSessionOwnerRows.listen(readChatsInView)
  $workingSessionIds.listen(readChatsInView)
  $sessionOwnerHintsVersion.listen(onOwnerHintsChanged)
  onSessionOpenConfirmationReleased(onConfirmationReleased)
  listenChatInView(readChatsInView)
  // Selection departure must invalidate bound scopes even behind an overlay.
  $selectedStoredSessionId.listen(onSelectedSessionChanged)
  $focusedSessionIsTile.listen(pruneInactiveSurfaces)
  // Fronting a tab opens its chat as selecting one does.
  $focusedStoredSessionId.listen(openFocusedChat)
  holdOpenReads((storedId, ownerScope) => bindAndOpenSurface(storedId, 'primary', ownerScope, false))
}
