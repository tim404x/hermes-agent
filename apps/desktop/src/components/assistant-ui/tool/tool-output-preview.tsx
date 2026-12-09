'use client'

import { useStore } from '@nanostores/react'
import { useMemo } from 'react'

import { ambientOwnerConnectionId, getApiRequestProfile } from '@/api/client'
import { useComposerScope } from '@/app/chat/composer/scope'
import { useSessionView } from '@/app/chat/session-view'
import {
  profileScopeForTranscriptSession,
  resolveActiveTranscriptSessionState
} from '@/app/contrib/hooks/use-background-sync'
import { Button } from '@/components/ui/button'
import { toolResultRecord } from '@/lib/tool-result-metadata'
import { useStoreSelector } from '@/lib/use-session-slice'
import { cn } from '@/lib/utils'
import {
  $toolOutputExpansion,
  formatToolOutputBytes,
  loadFullToolOutput,
  toolOutputExpansionKey
} from '@/store/tool-output-expansion'
import { transcriptTailState } from '@/store/transcript-tail'

import { buildToolView, inlineDiffFromResult, toolCopyPayload, type ToolPart } from './fallback-model'

/** Generous paint cap for one tool row the user explicitly expanded via "Show all". */
export const EXPANDED_TOOL_RENDER_CHARS = 512_000

export interface ToolOutputPreviewCopy {
  loadFullOutputFailed: string
  loadingFullOutput: string
  previewSummary: (size: string) => string
  previewSummaryUnknown: string
  retryLoadFullOutput: string
  showAllOutput: string
}

export interface ToolOutputPreviewState {
  effectiveResult: unknown
  isTruncatedPreview: boolean
  maxRenderChars?: number
  onShowAll?: () => void
  previewError?: string
  previewLoading: boolean
  resolveCopyText: (stablePart: ToolPart, fallbackText: string) => string | (() => Promise<string>)
}

/**
 * Subscribe one tool row to its on-demand full-output expansion entry without
 * re-rendering sibling rows. Non-truncated rows allocate no store entries.
 */
export function useToolOutputPreview(
  part: Pick<ToolPart, 'result' | 'resultRowId' | 'resultTruncated'>
): ToolOutputPreviewState {
  const { result, resultRowId, resultTruncated } = part
  const composerScope = useComposerScope()
  const { $runtimeId, $storedId, $transcriptStoredId } = useSessionView()
  const transcriptStoredId = useStoreSelector($transcriptStoredId ?? $storedId, id => id)
  const selectedStoredId = useStoreSelector($storedId, id => id)
  const runtimeId = useStoreSelector($runtimeId, id => id)
  const storedSessionId = transcriptStoredId ?? selectedStoredId

  // The owner this surface's transcript was read from (enclosing ComposerScope,
  // tile route, or bound runtime owner), so Show all and Copy fetch the row
  // that preview came from — and refuse rather than guessing on ambiguity.
  const {
    blocked: ownerBlocked,
    scope: previewScope,
    skipOwnerPin
  } = useMemo(() => {
    if (!resultTruncated || !storedSessionId) {
      return { blocked: false, scope: undefined, skipOwnerPin: false }
    }

    if (composerScope.ownerUnresolved) {
      return { blocked: true, scope: undefined, skipOwnerPin: false }
    }

    if (composerScope.profile) {
      return {
        blocked: false,
        scope: {
          connectionId: composerScope.connectionId,
          profile: composerScope.profile
        },
        skipOwnerPin: true
      }
    }

    const resolved = resolveActiveTranscriptSessionState(storedSessionId, runtimeId ?? '')

    if (resolved.status === 'ambiguous') {
      return { blocked: true, scope: undefined, skipOwnerPin: false }
    }

    if (resolved.status === 'resolved') {
      return {
        blocked: false,
        scope: profileScopeForTranscriptSession(resolved.session),
        skipOwnerPin: Boolean(resolved.session.ownerRoute || resolved.session.connectionId === null)
      }
    }

    const activeConnection = ambientOwnerConnectionId()
    const activeProfile = getApiRequestProfile()
    const activeTailScope =
      activeConnection || activeProfile
        ? { connectionId: activeConnection || undefined, profile: activeProfile || undefined }
        : undefined

    return {
      blocked: false,
      scope: transcriptTailState(storedSessionId, activeTailScope)?.profile,
      skipOwnerPin: false
    }
  }, [
    composerScope.connectionId,
    composerScope.ownerUnresolved,
    composerScope.profile,
    resultTruncated,
    runtimeId,
    storedSessionId
  ])

  const expansionKey =
    resultTruncated && resultRowId !== undefined && storedSessionId && !ownerBlocked
      ? toolOutputExpansionKey(storedSessionId, resultRowId, previewScope)
      : null

  const expansionAtom = useMemo(() => $toolOutputExpansion(expansionKey), [expansionKey])
  const expansion = useStore(expansionAtom)

  const expandedFull = expansion?.status === 'loaded'
  const effectiveResult = expandedFull ? expansion.result : result
  const isTruncatedPreview = Boolean(resultTruncated && resultRowId !== undefined && !expandedFull)
  const canFetch = isTruncatedPreview && Boolean(storedSessionId) && resultRowId !== undefined && !ownerBlocked

  const onShowAll = canFetch
    ? () => {
        void loadFullToolOutput(
          storedSessionId!,
          resultRowId!,
          previewScope,
          skipOwnerPin ? { skipOwnerPin: true } : undefined
        ).catch(() => undefined)
      }
    : undefined

  const resolveCopyText = (stablePart: ToolPart, fallbackText: string): string | (() => Promise<string>) => {
    if (!isTruncatedPreview || !storedSessionId || resultRowId === undefined) {
      return fallbackText
    }

    if (ownerBlocked) {
      return async () => {
        throw new Error('Session owner is ambiguous; cannot load full tool output safely.')
      }
    }

    // A failed fetch rejects into CopyButton's "Copy failed" state; copying the
    // clipped preview instead would report success for incomplete output.
    return async () => {
      const fullResult = await loadFullToolOutput(
        storedSessionId,
        resultRowId,
        previewScope,
        skipOwnerPin ? { skipOwnerPin: true } : undefined
      )
      const fullPart: ToolPart = { ...stablePart, result: fullResult, resultTruncated: undefined }
      const fullView = buildToolView(fullPart, inlineDiffFromResult(toolResultRecord(fullPart)))

      return toolCopyPayload(fullPart, fullView).text || fallbackText
    }
  }

  return {
    effectiveResult,
    isTruncatedPreview,
    maxRenderChars: expandedFull ? EXPANDED_TOOL_RENDER_CHARS : undefined,
    onShowAll,
    previewError: expansion?.status === 'error' ? expansion.error : undefined,
    previewLoading: expansion?.status === 'loading',
    resolveCopyText
  }
}

interface ToolOutputPreviewBarProps {
  bytes?: number
  copy: ToolOutputPreviewCopy
  error?: string
  loading: boolean
  onShowAll?: () => void
}

export function ToolOutputPreviewBar({ bytes, copy, error, loading, onShowAll }: ToolOutputPreviewBarProps) {
  const formattedSize = formatToolOutputBytes(bytes)
  const summary = error
    ? copy.loadFullOutputFailed
    : formattedSize
      ? copy.previewSummary(formattedSize)
      : copy.previewSummaryUnknown

  return (
    <div
      className="flex flex-wrap items-center justify-between gap-2 border-t border-(--ui-stroke-tertiary) pt-1.5 text-[length:calc(0.7rem*var(--conversation-meta-scale,1))] text-(--ui-text-tertiary)"
      data-slot="tool-output-preview-bar"
    >
      <span className={cn('min-w-0 truncate', error && 'text-destructive')} title={error}>
        {summary}
      </span>
      {onShowAll && (
        <Button
          className="h-6 px-2 text-[0.7rem]"
          disabled={loading}
          onClick={event => {
            event.stopPropagation()
            onShowAll()
          }}
          size="xs"
          type="button"
          variant="ghost"
        >
          {loading ? copy.loadingFullOutput : error ? copy.retryLoadFullOutput : copy.showAllOutput}
        </Button>
      )}
    </div>
  )
}
