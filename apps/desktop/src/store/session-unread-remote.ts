/**
 * Persisted unread flag sync (backend read-state watermark via
 * PATCH /api/sessions/{id} → the store's sessions.set_read).
 *
 * The sidebar's dot is fed by TWO sources (see session-dot-state.ts): the
 * runtime "turn finished in background" marker ($unreadFinishedSessionIds,
 * transient) and the backend's derived `unread` key (last_read_at watermark
 * vs last_active — survives restarts and is visible to every surface). This
 * module owns the WRITE side of the persisted flag: the row-level
 * "Mark as unread"/"Mark as read" toggle and the automatic clear when a
 * session is opened. The read side lives in session-dot-state.ts.
 *
 * Optimistic, then honest (AGENTS.md): paint the row immediately, PATCH the
 * backend, roll back visibly on failure. A list page already in flight when
 * we PATCH can land after the ack carrying the OLD value — the write guard
 * lets our value outrank that stale page briefly (#74570 pattern, same as
 * session-pin-sync.ts).
 *
 * NOTE: import cycle with ./session is inert — both modules only touch each
 * other's exports inside function bodies, never at module evaluation time.
 */
import { atom } from 'nanostores'

import { setSessionUnreadRemote } from '@/hermes'
import type { SessionInfo } from '@/types/hermes'

import { $cronSessions, $messagingSessions, $sessions, ownerLookupSessionRows, setCronSessions, setMessagingSessions, setSessions } from './session'

export const UNREAD_WRITE_GUARD_MS = 10_000

export interface UnreadOwnerScope {
  connectionId?: null | string
  profile?: null | string
  targetProfile?: null | string
}

/** id -> the value we wrote and when. Guarded rows outrank list pages. */
export const $unreadWriteGuard = atom<Map<string, { at: number; value: boolean }>>(new Map())

function normalizeOwnerProfile(profile: null | string | undefined): string {
  return (profile ?? '').trim() || 'default'
}

function rowMatchesOwnerScope(row: SessionInfo, scope: UnreadOwnerScope): boolean {
  const scopedConn = (scope.connectionId ?? '').trim()

  if (scopedConn && (row.connection_id ?? '').trim() !== scopedConn) {
    return false
  }

  const scopedProfile = (scope.targetProfile ?? scope.profile ?? '').trim()

  if (scopedProfile && normalizeOwnerProfile(row.profile) !== normalizeOwnerProfile(scopedProfile)) {
    return false
  }

  return true
}

function rowFor(storedId: string, ownerScope?: UnreadOwnerScope | null) {
  // Messaging rows (telegram, …) live outside recents — resolve across every
  // slice or their unread toggle silently no-ops (#126732). When an explicit
  // `(connectionId, profile)` owner scope is supplied, NEVER match a row from
  // a different gateway/profile that happens to share the same `storedId`.
  return ownerLookupSessionRows().find(
    row => row.id === storedId && (!ownerScope || rowMatchesOwnerScope(row, ownerScope))
  )
}

function patchUnread(storedId: string, unread: boolean, ownerScope?: UnreadOwnerScope | null): void {
  // Optimistic paint must land in the slice that owns the row: patching
  // recents alone leaves a messaging row's dot stale until the next refresh.
  const matches = (row: SessionInfo) => row.id === storedId && (!ownerScope || rowMatchesOwnerScope(row, ownerScope))

  setSessions(rows => rows.map(r => (matches(r) ? { ...r, unread } : r)))
  setMessagingSessions(rows => rows.map(r => (matches(r) ? { ...r, unread } : r)))
  setCronSessions(rows => rows.map(r => (matches(r) ? { ...r, unread } : r)))
}

function resolveRemoteOwner(
  row: SessionInfo | undefined,
  ownerScope?: UnreadOwnerScope | null
): string | undefined | { connectionId: string; profile: string } {
  const scopedConn = (ownerScope?.connectionId ?? '').trim()
  const scopedProfile = (ownerScope?.targetProfile ?? ownerScope?.profile ?? '').trim()

  if (scopedConn) {
    return {
      connectionId: scopedConn,
      profile: normalizeOwnerProfile(scopedProfile || row?.profile)
    }
  }

  if (scopedProfile) {
    return row?.connection_id?.trim()
      ? { connectionId: row.connection_id.trim(), profile: normalizeOwnerProfile(scopedProfile) }
      : normalizeOwnerProfile(scopedProfile)
  }

  if (!row) {
    return undefined
  }

  // A row listed from another gateway names its owner: the write must go
  // there, not to the window's connection, whose backend may lack the profile.
  return row.connection_id?.trim()
    ? { connectionId: row.connection_id, profile: row.profile || 'default' }
    : row.profile
}

/** Toggle the persisted unread flag: optimistic row update, then PATCH, then
 *  roll back visibly if the write fails. No-op for runtime-only sessions (a
 *  brand-new chat with no persisted row yet — there is nothing to flag),
 *  unless an explicit confirmed owner scope (`allowUnlisted`) targets a hidden
 *  session absent from the sidebar lists. */
export async function markSessionUnread(
  storedId: string,
  unread: boolean,
  ownerScope?: UnreadOwnerScope | null,
  options?: { allowUnlisted?: boolean }
): Promise<void> {
  const row = rowFor(storedId, ownerScope)

  if (!row && !options?.allowUnlisted) {
    return
  }

  const owner = resolveRemoteOwner(row, ownerScope)

  if (!row) {
    await setSessionUnreadRemote(storedId, unread, owner)

    return
  }

  const guard = new Map($unreadWriteGuard.get())
  guard.set(storedId, { at: Date.now(), value: unread })
  $unreadWriteGuard.set(guard)

  patchUnread(storedId, unread, ownerScope)

  try {
    await setSessionUnreadRemote(storedId, unread, owner)
  } catch (err) {
    // Roll back visibly: the backend kept the old value.
    const guard2 = new Map($unreadWriteGuard.get())
    guard2.delete(storedId)
    $unreadWriteGuard.set(guard2)
    patchUnread(storedId, !unread, ownerScope)
    throw err
  }
}

/** Opening a session clears its persisted unread flag (auto-mark-read).
 *  Best-effort: a failed PATCH is healed by the next honest refresh. */
export async function clearUnreadOnOpen(
  storedId: string,
  ownerScope?: UnreadOwnerScope | null,
  options?: { allowUnlisted?: boolean }
): Promise<void> {
  const row = rowFor(storedId, ownerScope)

  if (row) {
    if (row.unread === false || (!options?.allowUnlisted && row.unread !== true)) {
      return
    }
  } else if (!options?.allowUnlisted) {
    return
  }

  try {
    await markSessionUnread(storedId, false, ownerScope, options)
  } catch {
    // Ignore: the dot simply returns until a refresh reconciles.
  }
}

/** Release guard entries once a list page confirms the value we wrote. Call
 *  once at boot, next to watchSessionPins(). Listens to every slice — a
 *  messaging row's confirm arrives on $messagingSessions, never recents. */
export function watchUnreadWriteGuard(): void {
  const check = () => {
    const guard = $unreadWriteGuard.get()
    let changed = false

    for (const [id, entry] of guard) {
      const row = ownerLookupSessionRows().find(r => r.id === id)

      if (row && row.unread === entry.value) {
        guard.delete(id)
        changed = true
      }
    }

    if (changed) {
      $unreadWriteGuard.set(new Map(guard))
    }
  }

  $sessions.listen(check)
  $messagingSessions.listen(check)
  $cronSessions.listen(check)
}
