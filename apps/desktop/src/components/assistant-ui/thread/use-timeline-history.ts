import { useCallback, useEffect, useMemo, useState } from 'react'

import { useSessionView } from '@/app/chat/session-view'
import { sessionCreatedThisRun } from '@/app/session/hooks/use-session-actions/created-this-run'
import { useStoreSelector } from '@/lib/use-session-slice'
import { $activeGatewayProfile } from '@/store/profile'
import {
  $connection,
  $sessionOwnerHintsVersion,
  getSessionOwnerHint,
  getSessionOwnerHints
} from '@/store/session'
import { $transcriptTailBySessionId, transcriptTailState } from '@/store/transcript-tail'

import { cachedTimelineIndex, fetchTimelineIndex, type TimelineIndex, timelineIndexKey } from './timeline-index'
import { useTranscriptWindow } from './transcript-window'

/** Plain helper taking `hintsVersion` explicitly so React Compiler re-evaluates
 *  when persisted owner hints change, and refusing to let foreground
 *  `activeProfile` win when multiple hints compete on the same connection. */
function readUniqueTimelineOwnerHint(
  storedId: string,
  connectionId: string,
  activeProfile: string,
  _hintsVersion: number
) {
  const sameConnHints = getSessionOwnerHints(storedId).filter(hint => hint.connectionId.trim() === connectionId)

  if (sameConnHints.length > 1) {
    return undefined
  }

  return getSessionOwnerHint(storedId, { connectionId, profile: activeProfile })
}

/** A bounded metadata page after paint; more titles load only on explicit demand. */
export function useTimelineHistory() {
  const view = useSessionView()
  const { historyScope, ownerUnresolved, skipOwnerPin } = useTranscriptWindow()
  const rawStoredId = useStoreSelector(view.$storedId, id => id)
  const storedId = ownerUnresolved ? null : rawStoredId
  const runtimeId = useStoreSelector(view.$runtimeId, id => id)

  const hasConnection = useStoreSelector($connection, connection => Boolean(connection))
  const connectionId = useStoreSelector(
    $connection,
    connection => connection?.connectionId || (connection?.mode === 'local' ? 'local' : '')
  )

  const activeProfile = useStoreSelector($activeGatewayProfile, profile => profile)
  const hintsVersion = useStoreSelector($sessionOwnerHintsVersion, version => version)
  const tailStates = useStoreSelector($transcriptTailBySessionId, states => states)

  const owner =
    !historyScope && storedId && connectionId
      ? readUniqueTimelineOwnerHint(storedId, connectionId, activeProfile, hintsVersion)
      : undefined

  const activeScope = { connectionId: connectionId || undefined, profile: activeProfile || undefined }
  const tailScope =
    storedId && tailStates
      ? (transcriptTailState(storedId, activeScope)?.profile ?? transcriptTailState(storedId, null)?.profile)
      : undefined

  const connectionlessPrimary = hasConnection && !connectionId
  const effectiveSkipOwnerPin = skipOwnerPin || (connectionlessPrimary && !historyScope && !owner)

  const ownerConn = owner?.connectionId
  const ownerProfile = owner ? owner.targetProfile || owner.profile : undefined
  const scope = useMemo(
    () =>
      historyScope ??
      (ownerConn
        ? { connectionId: ownerConn, profile: ownerProfile }
        : (tailScope ??
          (connectionlessPrimary
            ? { connectionId: null, profile: activeProfile }
            : { connectionId, profile: activeProfile }))),
    [activeProfile, connectionId, connectionlessPrimary, historyScope, ownerConn, ownerProfile, tailScope]
  )

  const key = timelineIndexKey(storedId ?? '', scope, effectiveSkipOwnerPin)
  const [index, setIndex] = useState<{ key: string; value: TimelineIndex } | null>(null)
  const [failed, setFailed] = useState<string | null>(null)

  const loadMore = useCallback(
    async (beyondRowId?: number) => {
      if (!storedId) {
        return
      }

      // A freshly minted draft has no state.db row until the first prompt persists
      // it (#123622) — fetching its timeline before then only ever 404s, since an
      // empty local view already IS the correct (empty) render.
      if (sessionCreatedThisRun(storedId) && view.$messages.get().length === 0) {
        return
      }

      try {
        const value = await fetchTimelineIndex(storedId, scope, beyondRowId, effectiveSkipOwnerPin)

        if (view.$storedId.get() === storedId && view.$runtimeId.get() === runtimeId) {
          setIndex({ key, value })
          setFailed(null)
        }
      } catch {
        // Old backends keep the loaded rail and their explicit Show earlier path.
        setFailed(key)
      }
    },
    [effectiveSkipOwnerPin, key, runtimeId, scope, storedId, view]
  )

  useEffect(() => {
    if (!storedId) {
      return
    }

    const timer = window.setTimeout(() => {
      void loadMore()
    }, 200)

    return () => window.clearTimeout(timer)
  }, [loadMore, storedId])

  const value = index?.key === key ? index.value : cachedTimelineIndex(key)

  // The newest persisted prompt in the live tail — a scalar, so streaming
  // deltas never re-run this. Each new turn moves it once.
  const newestPromptRowId = useStoreSelector(view.$messages, messages => {
    for (let i = messages.length - 1; i >= 0; i--) {
      const message = messages[i]!

      if (message.role === 'user' && message.rowId !== undefined) {
        return message.rowId
      }
    }

    return undefined
  })

  // A complete index is a snapshot of the turns that existed when it was
  // read. When the live tail grows past its last mark (entries are
  // chronological), page it forward once per new prompt — no timer; an
  // incomplete index still pages on demand.
  const last = value?.entries.at(-1)?.rowId

  const stale =
    value?.complete === true && newestPromptRowId !== undefined && (last === undefined || last < newestPromptRowId)

  useEffect(() => {
    if (!stale || failed === key) {
      return
    }

    void loadMore(newestPromptRowId)
  }, [stale, failed, key, loadMore, newestPromptRowId])

  return { ...value, failed: failed === key, loadMore }
}
