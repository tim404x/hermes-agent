import { useStore } from '@nanostores/react'
import { useMemo } from 'react'

import { $connection } from '@/store/session'

import type { ComposerScope } from './composer/scope'
import { useChatOwner } from './use-chat-owner'

/**
 * The main composer's scope, with an existing chat's routing owner as an atomic
 * `(connectionId, profile)` pair.
 *
 * An explicit `owner` (confirmed runtime/open/hint route) wins atomically so a
 * legacy profile-only owner never mixes with an unrelated fallback connection.
 * When `owner` misses, the list-based fallback stays strictly within the active
 * connection and publishes backend `targetProfile` rather than a display alias.
 */
export function useChatAgentScope(
  sessionId: null | string,
  parentScope: ComposerScope,
  owner: { connectionId?: null | string; displayProfile?: string; profile?: string; profileOnly?: boolean; targetProfile?: string },
  activeConnectionId?: string
): ComposerScope {
  const connection = useStore($connection)
  const ambientConnectionId = connection?.connectionId?.trim() || (connection?.mode === 'local' ? 'local' : '')
  // Preserve `''` when on a legacy connectionless remote (`connection !== null`
  // with empty `connectionId`) so `useChatOwner` stays strictly on untagged
  // primary rows instead of falling back to unscoped foreign gateway hints.
  const explicitActive = activeConnectionId !== undefined ? activeConnectionId.trim() : undefined
  const scopedConnectionId =
    explicitActive !== undefined
      ? explicitActive || (connection ? '' : undefined)
      : ambientConnectionId || (connection ? '' : undefined)

  const explicitProfile = (owner.targetProfile || owner.profile)?.trim() || undefined
  const explicitConnectionId: null | string | undefined =
    owner.connectionId === null ? null : owner.connectionId?.trim() || undefined
  const explicitDisplayCandidate = owner.displayProfile?.trim() || owner.profile?.trim() || undefined
  const explicitDisplayProfile =
    explicitProfile && explicitDisplayCandidate && explicitDisplayCandidate !== explicitProfile
      ? explicitDisplayCandidate
      : undefined

  // A tile's scope or an explicit confirmed owner already names the agent and
  // wins below, so skip the session-list scan for it. Also skip when a tile
  // explicitly marked its owner unresolved (ambiguous same-connection rows).
  const needsFallback = Boolean(!parentScope.profile && !parentScope.ownerUnresolved && sessionId && !explicitProfile)
  const displayOwner = useChatOwner(needsFallback ? sessionId : null, scopedConnectionId)

  const fallbackProfile = displayOwner.targetProfile?.trim() || undefined
  const fallbackConnectionId: null | string | undefined =
    displayOwner.connectionId?.trim() || (scopedConnectionId === '' && fallbackProfile ? null : undefined)
  const fallbackDisplayCandidate = displayOwner.profile?.trim() || undefined
  const fallbackDisplayProfile =
    fallbackProfile && fallbackDisplayCandidate && fallbackDisplayCandidate !== fallbackProfile
      ? fallbackDisplayCandidate
      : undefined

  // Never cross a connection boundary on an unscoped fallback: if the fallback
  // names a connection, it must match the active connection.
  const fallbackAllowed = Boolean(
    needsFallback &&
      fallbackProfile &&
      (!fallbackConnectionId || (scopedConnectionId && fallbackConnectionId === scopedConnectionId))
  )

  const resolvedProfile = explicitProfile ?? (fallbackAllowed ? fallbackProfile : undefined)
  const resolvedConnectionId: null | string | undefined = explicitProfile
    ? explicitConnectionId
    : fallbackAllowed
      ? fallbackConnectionId
      : undefined
  const resolvedDisplayProfile = explicitProfile
    ? explicitDisplayProfile
    : fallbackAllowed
      ? fallbackDisplayProfile
      : undefined

  const fallbackAmbiguous = Boolean(needsFallback && displayOwner.ambiguous)

  return useMemo(() => {
    if ((parentScope.profile && !owner.profileOnly) || parentScope.ownerUnresolved || !sessionId) {
      return parentScope
    }

    if (fallbackAmbiguous) {
      return {
        ...parentScope,
        ownerUnresolved: true
      }
    }

    if (!resolvedProfile) {
      return parentScope
    }

    return {
      ...parentScope,
      connectionId: resolvedConnectionId === null ? null : resolvedConnectionId || undefined,
      displayProfile: resolvedDisplayProfile,
      profile: resolvedProfile,
      profileOnly: explicitProfile ? owner.profileOnly || !explicitConnectionId : displayOwner.profileOnly
    }
  }, [fallbackAmbiguous, owner.profileOnly, explicitConnectionId, explicitProfile, displayOwner.profileOnly, parentScope, resolvedConnectionId, resolvedDisplayProfile, resolvedProfile, sessionId])
}
