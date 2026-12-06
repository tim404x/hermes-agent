/**
 * Core-side mirror of each bot's live `canonical_session` metadata from the
 * polled Bot Mode roster.
 *
 * Lives in `src/store/` (zero dependency on `@hermes/plugin-sdk` or
 * `src/plugins/hermes-bots`) so core hooks like `use-background-sync.ts` can
 * read live canonical-chat activity fingerprints without creating a circular
 * core <-> plugin-sdk import cycle.
 */
import { atom } from 'nanostores'

import { normalizeProfileKey } from '@/store/profile'
import type { SessionOwnerRoute } from '@/store/session-request-router'

export interface BotRosterCanonicalEntry {
  canonicalId: string
  connectionId?: string
  lastActive?: number
  liveMessageCount?: number
  messageCount?: number
  preview?: string
  profile: string
  resolvedId?: string
  targetProfile?: string
  updatedAt?: number
}

export const $botRosterCanonicalRows = atom<BotRosterCanonicalEntry[]>([])

export function setBotRosterCanonicalRows(entries: BotRosterCanonicalEntry[]): void {
  $botRosterCanonicalRows.set(entries)
}

/** Canonical activity fingerprint for a single roster entry, or null when the
 *  entry lacks strict owner identity or any activity signal. */
export function botRosterCanonicalFingerprint(entry: BotRosterCanonicalEntry): string | null {
  const entryConn = (entry.connectionId ?? '').trim()
  const rawEntryProfile = (entry.targetProfile ?? entry.profile ?? '').trim()
  const canonicalId = (entry.canonicalId ?? '').trim()
  const resolvedId = (entry.resolvedId ?? '').trim()

  if (!entryConn || !rawEntryProfile || (!canonicalId && !resolvedId)) {
    return null
  }

  const hasActivitySignal =
    entry.lastActive !== undefined ||
    entry.updatedAt !== undefined ||
    entry.messageCount !== undefined ||
    entry.liveMessageCount !== undefined ||
    entry.preview !== undefined

  if (!hasActivitySignal) {
    return null
  }

  const entryProfile = normalizeProfileKey(rawEntryProfile)

  return [
    'roster',
    entryConn,
    entryProfile,
    canonicalId,
    resolvedId,
    entry.messageCount ?? '',
    entry.liveMessageCount ?? '',
    entry.lastActive ?? '',
    entry.updatedAt ?? '',
    entry.preview ?? ''
  ].join(':')
}

/** Live roster fingerprint for a hidden Bot Chat tile whose session has no
 *  sidebar `listRow`. Strictly scoped by `(connectionId, targetProfile, storedId)`:
 *  missing owner fields on EITHER the tile or the roster entry NEVER act as
 *  wildcards and NEVER authorize a skip. Returns null when no exact-owner
 *  roster row carries activity metadata, so unowned/unknown tiles always fetch. */
export function findBotRosterCanonicalFingerprint(tile: {
  ownerRoute?: SessionOwnerRoute
  storedSessionId: string
}): string | null {
  const rows = $botRosterCanonicalRows.get()

  if (!rows.length) {
    return null
  }

  const storedId = (tile.storedSessionId ?? '').trim()
  const route = tile.ownerRoute
  const routeConn = (route?.connectionId ?? '').trim()
  const rawRouteProfile = (route?.targetProfile ?? route?.profile ?? '').trim()

  if (!storedId || !route || !routeConn || !rawRouteProfile) {
    return null
  }

  const routeProfile = normalizeProfileKey(rawRouteProfile)

  for (const entry of rows) {
    const canonicalId = (entry.canonicalId ?? '').trim()
    const resolvedId = (entry.resolvedId ?? '').trim()

    if (canonicalId !== storedId && resolvedId !== storedId) {
      continue
    }

    const entryConn = (entry.connectionId ?? '').trim()
    const rawEntryProfile = (entry.targetProfile ?? entry.profile ?? '').trim()

    // Strict scoping: missing owner fields on the roster entry never wildcard.
    if (!entryConn || !rawEntryProfile) {
      continue
    }

    const entryProfile = normalizeProfileKey(rawEntryProfile)

    if (entryConn !== routeConn || entryProfile !== routeProfile) {
      continue
    }

    return botRosterCanonicalFingerprint(entry)
  }

  return null
}
