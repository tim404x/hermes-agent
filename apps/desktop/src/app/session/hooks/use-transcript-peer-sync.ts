import { type MutableRefObject, useEffect } from 'react'

import {
  hydrateStoredSessionTranscript,
  profileScopeForTranscriptSession,
  resolveActiveTranscriptSessionState
} from '@/app/contrib/hooks/use-background-sync'
import type { ClientSessionState } from '@/app/types'
import { sessionWindowKey } from '@/lib/browser-window'
import { $activeGatewayProfile } from '@/store/profile'
import { $connection, ownerLookupSessionRows, sessionMatchesStoredId } from '@/store/session'
import { $sessionTiles, runtimeSessionOwner } from '@/store/session-states'
import { onTranscriptChanged, type TranscriptChangedPayload } from '@/store/transcript-sync'
import { secondaryWindowOwnerRoute } from '@/store/windows'

type PeerSyncScopeResolution =
  | { status: 'ambiguous' }
  | { scope: ReturnType<typeof profileScopeForTranscriptSession>; status: 'ready' }

function resolvePeerSyncScope(
  storedSessionId: string,
  runtimeId: string,
  fallbackProfile?: null | string
): PeerSyncScopeResolution {
  const verifiedTileOwner = $sessionTiles
    .get()
    .find(tile => tile.storedSessionId === storedSessionId && tile.runtimeId === runtimeId)?.ownerRoute

  if (verifiedTileOwner) {
    return {
      scope: profileScopeForTranscriptSession({ ownerRoute: verifiedTileOwner, profile: verifiedTileOwner.profile }),
      status: 'ready'
    }
  }

  // Prefer the socket-proven runtime owner over any stored-ID hint so an
  // unlisted remote runtime cannot be hijacked by a stale hint for the same id
  // on another gateway.
  const runtimeOwner = runtimeSessionOwner(runtimeId)

  if (runtimeOwner && typeof runtimeOwner === 'object') {
    return { scope: runtimeOwner, status: 'ready' }
  }

  const matchingRows = ownerLookupSessionRows().filter(session => sessionMatchesStoredId(session, storedSessionId))
  const uniqueRow = matchingRows.length === 1 ? matchingRows[0] : null
  const uniqueConnectionId = uniqueRow?.connection_id?.trim() || null

  if (uniqueConnectionId) {
    return {
      scope: {
        connectionId: uniqueConnectionId,
        profile:
          uniqueRow?.profile ??
          fallbackProfile ??
          (typeof runtimeOwner === 'string' ? runtimeOwner : undefined) ??
          'default'
      },
      status: 'ready'
    }
  }

  const resolved = resolveActiveTranscriptSessionState(storedSessionId, runtimeId)

  if (resolved.status === 'ambiguous') {
    return { status: 'ambiguous' }
  }

  if (resolved.status === 'resolved' && resolved.session.ownerRoute) {
    return { scope: profileScopeForTranscriptSession(resolved.session), status: 'ready' }
  }

  return {
    scope:
      fallbackProfile ??
      (resolved.status === 'resolved' ? profileScopeForTranscriptSession(resolved.session) : undefined) ??
      (typeof runtimeOwner === 'string' ? runtimeOwner : undefined),
    status: 'ready'
  }
}

function payloadMatchesViewScope(
  payload: TranscriptChangedPayload,
  storedSessionId: string,
  ownerScope: ReturnType<typeof profileScopeForTranscriptSession>
): boolean {
  if (payload.connectionId === undefined && payload.profile === undefined) {
    return true
  }

  const windowOwner = secondaryWindowOwnerRoute()
  const ambientConnectionId = $connection.get()?.connectionId ?? windowOwner?.connectionId ?? null
  const ambientProfile = $connection.get()?.profile ?? windowOwner?.profile ?? $activeGatewayProfile.get()

  const viewConnectionId =
    ownerScope && typeof ownerScope === 'object' ? (ownerScope.connectionId ?? ambientConnectionId) : ambientConnectionId
  const viewProfile =
    ownerScope && typeof ownerScope === 'object'
      ? ownerScope.profile
      : typeof ownerScope === 'string'
        ? ownerScope
        : ambientProfile

  return (
    sessionWindowKey({
      connectionId: payload.connectionId,
      profile: payload.profile,
      sessionId: storedSessionId
    }) ===
    sessionWindowKey({
      connectionId: viewConnectionId,
      profile: viewProfile,
      sessionId: storedSessionId
    })
  )
}

interface TranscriptPeerSyncOptions {
  activeSessionIdRef: MutableRefObject<string | null>
  busyRef: MutableRefObject<boolean>
  selectedStoredSessionIdRef: MutableRefObject<string | null>
  updateSessionState: (
    sessionId: string,
    updater: (state: ClientSessionState) => ClientSessionState,
    storedSessionId?: string | null
  ) => ClientSessionState
}

/**
 * When another window finishes a turn on a stored session this window is
 * showing, re-pull that transcript. The completing window does not receive
 * its own broadcast. Submit still refuses if this pull has not landed yet.
 */
export function useTranscriptPeerSync({
  activeSessionIdRef,
  busyRef,
  selectedStoredSessionIdRef,
  updateSessionState
}: TranscriptPeerSyncOptions): void {
  useEffect(() => {
    let cancelled = false

    const unsubscribe = onTranscriptChanged(payload => {
      const storedSessionId = payload.sessionId

      if (!storedSessionId) {
        return
      }
      void (async () => {
        const selected = selectedStoredSessionIdRef.current
        const runtimeId = activeSessionIdRef.current

        if (!cancelled && selected === storedSessionId && runtimeId && !busyRef.current) {
          const resolved = resolvePeerSyncScope(storedSessionId, runtimeId)

          if (resolved.status === 'ready' && payloadMatchesViewScope(payload, storedSessionId, resolved.scope)) {
            await hydrateStoredSessionTranscript({
              attempts: 1,
              isOwnerStillConfirmed: () => {
                const live = resolvePeerSyncScope(storedSessionId, runtimeId)

                return live.status === 'ready' && payloadMatchesViewScope(payload, storedSessionId, live.scope)
              },
              runtimeSessionId: runtimeId,
              skipOwnerPin: true,
              storedProfile: resolved.scope,
              storedSessionId,
              updateSessionState
            })
          }
        }

        if (cancelled) {
          return
        }

        for (const tile of $sessionTiles.get()) {
          if (tile.storedSessionId !== storedSessionId || !tile.runtimeId || tile.runtimeId === runtimeId) {
            continue
          }

          const tileRuntimeId = tile.runtimeId
          const resolved: PeerSyncScopeResolution = tile.ownerRoute
            ? {
                scope: profileScopeForTranscriptSession({
                  ownerRoute: tile.ownerRoute,
                  profile: tile.ownerProfile ?? tile.ownerRoute.profile
                }),
                status: 'ready'
              }
            : resolvePeerSyncScope(storedSessionId, tileRuntimeId, tile.ownerProfile)

          if (resolved.status !== 'ready' || !payloadMatchesViewScope(payload, storedSessionId, resolved.scope)) {
            continue
          }

          await hydrateStoredSessionTranscript({
            attempts: 1,
            isOwnerStillConfirmed: () => {
              const liveTile = $sessionTiles
                .get()
                .find(candidate => candidate.storedSessionId === storedSessionId && candidate.runtimeId === tileRuntimeId)

              if (!liveTile) {
                return false
              }

              const live: PeerSyncScopeResolution = liveTile.ownerRoute
                ? {
                    scope: profileScopeForTranscriptSession({
                      ownerRoute: liveTile.ownerRoute,
                      profile: liveTile.ownerProfile ?? liveTile.ownerRoute.profile
                    }),
                    status: 'ready'
                  }
                : resolvePeerSyncScope(storedSessionId, tileRuntimeId, liveTile.ownerProfile)

              return live.status === 'ready' && payloadMatchesViewScope(payload, storedSessionId, live.scope)
            },
            runtimeSessionId: tileRuntimeId,
            skipOwnerPin: true,
            storedProfile: resolved.scope,
            storedSessionId,
            updateSessionState
          })

          if (cancelled) {
            return
          }
        }
      })()
    })

    return () => {
      cancelled = true
      unsubscribe()
    }
  }, [activeSessionIdRef, busyRef, selectedStoredSessionIdRef, updateSessionState])
}
