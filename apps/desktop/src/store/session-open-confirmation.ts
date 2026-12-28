/**
 * Submit safety gate for paint-first bot switches.
 *
 * When an in-place bot click paints the roster's `canonical_session`
 * immediately while consulting the canonical title registry in parallel,
 * display is provisional until the registry confirms the session identity:
 *
 * - `confirmed`: the painted session IS the canonical tip — queued/held submits
 *   proceed immediately and the exact scoped hold is retired.
 * - `redirected`: compression rotated the lineage tip (or a different canonical
 *   row won) — held submits retarget cleanly to the confirmed tip, while steers
 *   refuse fail-closed rather than hitting an unconfirmed old tip.
 * - `failed`: the registry could not be confirmed (or an unconfirmed preview
 *   was superseded before confirmation landed) — held submits refuse
 *   fail-closed so a user prompt never lands in an unverified chat, and the
 *   failure stays latched until an authoritative confirmed reopen for that
 *   exact `(connectionId, targetProfile, storedId)` clears it or the surface
 *   unmounts/disposes.
 */

export type SessionOpenConfirmationVerdict =
  | { reason?: string; status: 'failed'; superseded?: boolean }
  | { sessionId: string; status: 'confirmed' }
  | { sessionId: string; status: 'redirected' }

export interface SessionOpenConfirmationScope {
  connectionId?: null | string
  generation?: number
  profile?: null | string
  targetProfile?: null | string
}

interface HoldEntry {
  generation: number
  promise: Promise<SessionOpenConfirmationVerdict>
  settled: SessionOpenConfirmationVerdict | null
  token: number
}

const holdsByScopedKey = new Map<string, HoldEntry>()
const releaseListeners = new Set<() => void>()
let nextHoldToken = 0

function notifyConfirmationReleased(): void {
  for (const listener of releaseListeners) {
    listener()
  }
}

/** Subscribe to confirmed/explicit hold releases so open-chat read tracking can catch up immediately. */
export function onSessionOpenConfirmationReleased(listener: () => void): () => void {
  releaseListeners.add(listener)

  return () => {
    releaseListeners.delete(listener)
  }
}

function normalizeConfirmationProfile(profile: null | string | undefined): string {
  const trimmed = (profile ?? '').trim()

  return trimmed || 'default'
}

export function sessionOpenConfirmationKey(
  storedSessionId: null | string | undefined,
  scope?: SessionOpenConfirmationScope | null
): string | null {
  const id = (storedSessionId ?? '').trim()

  if (!id) {
    return null
  }

  const connectionId = (scope?.connectionId ?? '').trim()
  const targetProfile = normalizeConfirmationProfile(scope?.targetProfile?.trim() || scope?.profile)

  return JSON.stringify([connectionId, targetProfile, id])
}

/** Register a scoped confirmation hold for `(connectionId, targetProfile, paintedSessionId)`
 *  BEFORE painting it. Returns a surface-disposal release callback that clears
 *  only this exact registration when the unconfirmed surface genuinely unmounts.
 *  Do NOT call the returned disposer on supersession — resolve the confirmation
 *  with `{ status: 'failed', superseded: true }` so the old preview stays
 *  guarded against queued drains until an authoritative confirmed reopen clears
 *  it or the surface actually unmounts. */
export function holdSubmitsUntilConfirmed(
  paintedSessionId: string,
  confirmation: Promise<SessionOpenConfirmationVerdict>,
  scope?: SessionOpenConfirmationScope | null
): () => void {
  const key = sessionOpenConfirmationKey(paintedSessionId, scope)

  if (!key) {
    return () => undefined
  }

  const token = ++nextHoldToken
  const generation =
    typeof scope?.generation === 'number' && Number.isFinite(scope.generation) ? scope.generation : token

  const safePromise: Promise<SessionOpenConfirmationVerdict> = Promise.resolve(confirmation).then(
    verdict => {
      const current = holdsByScopedKey.get(key)

      if (current?.token === token) {
        current.settled = verdict

        if (verdict.status === 'confirmed') {
          holdsByScopedKey.delete(key)
          notifyConfirmationReleased()
        }
      }

      return verdict
    },
    error => {
      const verdict: SessionOpenConfirmationVerdict = {
        reason: error instanceof Error ? error.message : String(error ?? 'Confirmation failed'),
        status: 'failed'
      }

      const current = holdsByScopedKey.get(key)

      if (current?.token === token) {
        current.settled = verdict
      }

      return verdict
    }
  )

  holdsByScopedKey.set(key, { generation, promise: safePromise, settled: null, token })

  return () => {
    const current = holdsByScopedKey.get(key)

    if (current?.token === token) {
      holdsByScopedKey.delete(key)
    }
  }
}

/** Synchronous check so normal sends (no active hold) pay zero extra microtask ticks. */
export function hasSessionOpenConfirmationHold(
  storedSessionId: null | string | undefined,
  scope?: SessionOpenConfirmationScope | null
): boolean {
  const key = sessionOpenConfirmationKey(storedSessionId, scope)

  return Boolean(key && holdsByScopedKey.has(key))
}

/** True when ANY profile on `connectionId` has an active/latched confirmation hold for `storedSessionId`.
 *  Used to fail closed when a caller passes a connection-only scope without naming a profile. */
export function hasAnyConfirmationHoldForConnection(
  storedSessionId: null | string | undefined,
  connectionId: null | string | undefined
): boolean {
  const id = (storedSessionId ?? '').trim()
  const conn = (connectionId ?? '').trim()

  if (!id || !conn) {
    return false
  }

  for (const key of holdsByScopedKey.keys()) {
    try {
      const [heldConn, , heldId] = JSON.parse(key) as [string, string, string]

      if (heldConn === conn && heldId === id) {
        return true
      }
    } catch {
      // Ignore malformed keys.
    }
  }

  return false
}

/** Non-blocking inspection of a scoped hold's current state: `'pending'` while
 *  unresolved, the latched `SessionOpenConfirmationVerdict` once settled
 *  (`failed` / `redirected`), or `null` when no hold is armed. */
export function peekSessionOpenConfirmation(
  storedSessionId: null | string | undefined,
  scope?: SessionOpenConfirmationScope | null
): 'pending' | SessionOpenConfirmationVerdict | null {
  const key = sessionOpenConfirmationKey(storedSessionId, scope)

  if (!key) {
    return null
  }

  const entry = holdsByScopedKey.get(key)

  if (!entry) {
    return null
  }

  return entry.settled ?? 'pending'
}

/** Current generation for an armed scoped hold, or null when unheld. */
export function getSessionOpenConfirmationGeneration(
  storedSessionId: null | string | undefined,
  scope?: SessionOpenConfirmationScope | null
): number | null {
  const key = sessionOpenConfirmationKey(storedSessionId, scope)

  if (!key) {
    return null
  }

  return holdsByScopedKey.get(key)?.generation ?? null
}

/** Await the active confirmation hold for `(connectionId, targetProfile, storedSessionId)`,
 *  or null if none is armed. */
export async function awaitSessionOpenConfirmation(
  storedSessionId: null | string | undefined,
  scope?: SessionOpenConfirmationScope | null
): Promise<SessionOpenConfirmationVerdict | null> {
  const key = sessionOpenConfirmationKey(storedSessionId, scope)

  if (!key) {
    return null
  }

  const entry = holdsByScopedKey.get(key)

  if (!entry) {
    return null
  }

  return entry.settled ?? entry.promise
}

/** Clear a hold for one exact `(connectionId, targetProfile, storedSessionId)`
 *  on an authoritative confirmed reopen (or all holds in tests when called with
 *  `undefined`). When `scope.generation` is supplied, only retires holds whose
 *  generation is `<= scope.generation` so a stale completion cannot clear a
 *  newer open's hold. */
export function clearSessionOpenConfirmation(
  storedSessionId?: null | string,
  scope?: SessionOpenConfirmationScope | null
): void {
  if (storedSessionId === undefined) {
    holdsByScopedKey.clear()

    return
  }

  const key = sessionOpenConfirmationKey(storedSessionId, scope)

  if (!key) {
    return
  }

  const entry = holdsByScopedKey.get(key)

  if (!entry) {
    return
  }

  if (
    typeof scope?.generation === 'number' &&
    Number.isFinite(scope.generation) &&
    entry.generation > scope.generation
  ) {
    return
  }

  holdsByScopedKey.delete(key)
  notifyConfirmationReleased()
}
