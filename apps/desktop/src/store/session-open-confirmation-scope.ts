/**
 * Shared `(connectionId, targetProfile)` scope derivation for
 * `session-open-confirmation.ts`.
 *
 * Kept separate from `session-open-confirmation.ts` so the hold store stays
 * leaf-level (zero cycles with `session.ts`, `session-states.ts`, or
 * `profile.ts`) while every write/selection boundary (`submit.ts`,
 * `use-prompt-actions/index.ts`, `session-tile-actions.ts`,
 * `use-composer-submit.ts`, `open-session.ts`, `session.ts`,
 * `session-states.ts`, `session-unread.ts`) resolves the exact same hold key.
 */
import { $activeGatewayProfile, normalizeProfileKey } from '@/store/profile'
import { $connection, getSessionOwnerHint } from '@/store/session'
import {
  awaitSessionOpenConfirmation,
  hasSessionOpenConfirmationHold,
  type SessionOpenConfirmationScope
} from '@/store/session-open-confirmation'
import type { SessionOwnerScope } from '@/store/session-request-router'
import { knownOwnerForSession } from '@/store/session-states'

function ambientConnectionId(): string {
  const connection = $connection.get()
  const explicit = (connection?.connectionId ?? '').trim()

  if (explicit) {
    return explicit
  }

  return connection?.mode === 'local' ? 'local' : ''
}

export function confirmationScopeFromOwner(
  owner: SessionOwnerScope | null | undefined,
  fallback?: { connectionId?: null | string; profile?: null | string; targetProfile?: null | string }
): SessionOpenConfirmationScope {
  if (owner && typeof owner === 'object') {
    const profile = normalizeProfileKey(owner.targetProfile || owner.profile)

    return {
      connectionId: (owner.connectionId ?? '').trim(),
      profile: normalizeProfileKey(owner.profile),
      targetProfile: profile
    }
  }

  const connectionId = (fallback?.connectionId ?? '').trim() || ambientConnectionId()

  const profile = normalizeProfileKey(
    (typeof owner === 'string' && owner.trim()) ||
      fallback?.targetProfile ||
      fallback?.profile ||
      $activeGatewayProfile.get()
  )

  return {
    connectionId,
    profile,
    targetProfile: profile
  }
}

export function resolveSessionConfirmationScope(
  storedSessionId: null | string | undefined,
  sessionId?: null | string,
  ownerOverride?: SessionOwnerScope | null
): SessionOpenConfirmationScope {
  if (ownerOverride) {
    return confirmationScopeFromOwner(ownerOverride)
  }

  const owner =
    knownOwnerForSession(storedSessionId) ??
    knownOwnerForSession(sessionId) ??
    (storedSessionId ? getSessionOwnerHint(storedSessionId) : undefined)

  return confirmationScopeFromOwner(owner)
}

export type SteerConfirmationGateResult =
  | { allowed: true }
  | { allowed: false; reason?: string; redirectedTo?: string; status: 'failed' | 'redirected' }

/** Shared confirmation-hold gate for busy steering writes (`session.steer`,
 *  `session.redirect`, hidden steer). Never forwards a steer to an unconfirmed
 *  or rotated old tip — fails closed on failure OR redirect so the composer
 *  preserves user input without mutating the wrong session. */
export async function waitForSteerConfirmation(
  storedSessionId: null | string | undefined,
  scope: SessionOpenConfirmationScope
): Promise<SteerConfirmationGateResult> {
  if (!storedSessionId || !hasSessionOpenConfirmationHold(storedSessionId, scope)) {
    return { allowed: true }
  }

  const verdict = await awaitSessionOpenConfirmation(storedSessionId, scope)

  if (!verdict || verdict.status === 'failed') {
    return { allowed: false, reason: verdict?.reason, status: 'failed' }
  }

  if (verdict.status === 'redirected' && verdict.sessionId && verdict.sessionId !== storedSessionId) {
    return { allowed: false, redirectedTo: verdict.sessionId, status: 'redirected' }
  }

  if (hasSessionOpenConfirmationHold(storedSessionId, scope)) {
    return { allowed: false, status: 'failed' }
  }

  return { allowed: true }
}
