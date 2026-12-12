// @vitest-environment jsdom
import { act, cleanup, fireEvent, render, renderHook, screen, waitFor } from '@testing-library/react'
import { atom } from 'nanostores'
import type { ComponentProps, ReactNode } from 'react'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import {
  hermesApi,
  ownerScoped,
  setApiRequestConnection,
  setApiRequestLocalMode,
  setApiRequestProfile,
  setSessionOwnerResolver
} from '@/api/client'
import { speakText } from '@/api/system'
import { useComposerVoice } from '@/app/chat/composer/hooks/use-composer-voice'
import { useVoiceConversation } from '@/app/chat/composer/hooks/use-voice-conversation'
import { useVoiceLiveConversation } from '@/app/chat/composer/hooks/use-voice-live-conversation'
import { useVoiceRecorder } from '@/app/chat/composer/hooks/use-voice-recorder'
import {
  type ComposerScope,
  ComposerScopeProvider,
  MAIN_COMPOSER_SCOPE,
  useComposerScope
} from '@/app/chat/composer/scope'
import {
  listTileSessionRow,
  resolveTileActionOwner,
  useSessionTileActions
} from '@/app/chat/session-tile-actions'
import { PRIMARY_SESSION_VIEW, type SessionView, SessionViewProvider } from '@/app/chat/session-view'
import { _resetTranscriptBackfillForTests } from '@/app/chat/transcript-backfill'
import {
  profileScopeForTranscriptSession,
  reconcileActiveTranscript,
  reconcileTileTranscripts,
  resolveActiveTranscriptSession,
  resolveActiveTranscriptSessionState,
  resolveTileTranscriptOwner
} from '@/app/contrib/hooks/use-background-sync'
import { useTranscriptWindow } from '@/components/assistant-ui/thread/transcript-window'
import { toolEntryDisclosureId } from '@/components/assistant-ui/tool/fallback-model/targets'
import { toChatMessages } from '@/lib/chat-messages'
import { createClientSessionState } from '@/lib/chat-runtime'
import { clearVoiceClientConfigCache, fetchVoiceClientConfig } from '@/lib/voice-client-direct'
import { type VoiceLiveHandlers, VoiceLiveSession } from '@/lib/voice-live'
import { $primaryGatewayRoute } from '@/store/gateway-primary-route'
import { $activeGatewayProfile, $activeProfile, $profiles } from '@/store/profile'
import {
  $activeSessionId,
  $cronSessions,
  $messages,
  $messagingSessions,
  $selectedStoredSessionId,
  $sessions,
  $unlistedSessionOwnerRows,
  _resetSessionOwnerHintsForTests,
  setConnection,
  setSessionOwnerHint
} from '@/store/session'
import {
  $sessionStates,
  $sessionTiles,
  clearAllSessionStates,
  setSessionTileDelegate
} from '@/store/session-states'
import { clearToolOutputExpansions } from '@/store/tool-output-expansion'
import { $toolDisclosureStates, setToolDisclosureOpen } from '@/store/tool-view'
import { clearTranscriptTailPaging, recordTranscriptTail } from '@/store/transcript-tail'
import { makeSessionInfo } from '@/test/session-info'

import { ChatRuntimeBoundary } from '.'

const gatewayMocks = vi.hoisted(() => ({
  requestGatewayForAgent: vi.fn((..._args: unknown[]): Promise<unknown> => Promise.resolve({ ok: true })),
  requestGatewayForProfile: vi.fn((..._args: unknown[]): Promise<unknown> => Promise.resolve({ ok: true })),
  retainGatewayForSessionTurn: vi.fn((..._args: unknown[]) => () => undefined)
}))

const clipboardMocks = vi.hoisted(() => ({
  writeClipboardText: vi.fn(async (_text: string) => undefined)
}))

vi.mock('@/store/gateway', async importOriginal => {
  const actual = await importOriginal<Record<string, unknown>>()

  return {
    ...actual,
    requestGatewayForAgent: (...args: unknown[]) => gatewayMocks.requestGatewayForAgent(...args),
    requestGatewayForProfile: (...args: unknown[]) => gatewayMocks.requestGatewayForProfile(...args),
    retainGatewayForSessionTurn: (...args: unknown[]) => gatewayMocks.retainGatewayForSessionTurn(...args)
  }
})

vi.mock('@/lib/clipboard', () => ({
  writeClipboardText: (text: string) => clipboardMocks.writeClipboardText(text)
}))

vi.mock('@assistant-ui/react', async importOriginal => ({
  ...(await importOriginal<Record<string, unknown>>()),
  useAuiState: (select: (state: unknown) => unknown) =>
    select({ message: { id: 'msg-owner-risk', status: { type: 'complete' } }, thread: { isRunning: false } })
}))

const { ToolFallback } = await import('@/components/assistant-ui/tool/fallback')

function installSyntheticApi(
  impl: (request: Record<string, unknown>) => Promise<unknown> = async () => ({
    ok: true,
    session: { id: 'synth-voice-1' },
    transport: { sdp: 'v=0\r\nanswer', type: 'answer' }
  })
) {
  const api = vi.fn(impl)
  Object.defineProperty(window, 'hermesDesktop', { configurable: true, value: { api } })

  return api
}

function installSyntheticWebRTC(onBeforeOffer?: () => void) {
  const channel = { addEventListener: () => undefined, readyState: 'open' as const, send: () => undefined }

  const PeerConnection = class {
    addEventListener = () => undefined
    connectionState = 'new'
    createDataChannel = () => channel
    createOffer = async () => {
      onBeforeOffer?.()

      return {}
    }
    iceGatheringState = 'complete'
    localDescription = { sdp: 'v=0\r\noffer' }
    setLocalDescription = async () => undefined
    setRemoteDescription = async () => undefined
  }

  Object.defineProperty(globalThis, 'RTCPeerConnection', { configurable: true, value: PeerConnection })
  Object.defineProperty(window.navigator, 'mediaDevices', {
    configurable: true,
    value: { getUserMedia: async () => ({ getAudioTracks: () => [] }) }
  })
}

const silentVoiceHandlers: VoiceLiveHandlers = {
  onClosed: () => undefined,
  onDelegation: () => undefined,
  onError: () => undefined
}

function makeTruncatedToolPart(rowId = 42): ComponentProps<typeof ToolFallback> {
  const hydrated = toChatMessages([
    {
      content: '',
      id: 10,
      role: 'assistant',
      timestamp: 1000,
      tool_calls: [
        {
          function: { arguments: JSON.stringify({ command: 'cat secret.log' }), name: 'terminal' },
          id: 'call-owner-risk',
          type: 'function'
        }
      ]
    },
    {
      content: JSON.stringify({ exit_code: 0, output: 'P'.repeat(2048) }),
      content_bytes: 9000,
      content_chars: 9000,
      content_truncated: true,
      id: rowId,
      role: 'tool',
      timestamp: 1001,
      tool_call_id: 'call-owner-risk',
      tool_name: 'terminal'
    } as never
  ])

  return hydrated[0]!.parts[0] as unknown as ComponentProps<typeof ToolFallback>
}

describe('Desktop ownership risks — defensive regressions (synthetic local owners)', () => {
  beforeEach(() => {
    vi.clearAllMocks()
    _resetSessionOwnerHintsForTests({ storage: true })
    _resetTranscriptBackfillForTests()
    clearAllSessionStates()
    clearTranscriptTailPaging()
    clearToolOutputExpansions()
    clearVoiceClientConfigCache()
    setSessionOwnerResolver(null)
    setApiRequestConnection(null)
    setApiRequestProfile(null)
    setApiRequestLocalMode(false)
    $sessionTiles.set([])
    $sessions.set([])
    $cronSessions.set([])
    $messagingSessions.set([])
    $unlistedSessionOwnerRows.set([])
    $toolDisclosureStates.set({})
    $activeSessionId.set(null)
    $selectedStoredSessionId.set(null)
    $messages.set([])
    $primaryGatewayRoute.set({ connectionId: null, mode: null })
    $activeGatewayProfile.set('default')
    $activeProfile.set('default')
    $profiles.set([])
    setConnection(null)
  })

  afterEach(() => {
    cleanup()
    clearAllSessionStates()
    clearTranscriptTailPaging()
    clearToolOutputExpansions()
    clearVoiceClientConfigCache()
    setSessionOwnerResolver(null)
    setApiRequestConnection(null)
    setApiRequestProfile(null)
    setApiRequestLocalMode(false)
    $sessionTiles.set([])
    $sessions.set([])
    $toolDisclosureStates.set({})
    setConnection(null)
    Reflect.deleteProperty(window, 'hermesDesktop')
    Reflect.deleteProperty(globalThis, 'RTCPeerConnection')
    Reflect.deleteProperty(window.navigator, 'mediaDevices')
  })

  describe('Risk 1: Voice routing preserves legacy primary connectionId: null and refuses unresolved owners', () => {
    it('does not substitute foreground registry connectionId on Voice Live POST, speakText, or voice-config', async () => {
      installSyntheticWebRTC()
      const api = installSyntheticApi(async req => {
        if (req.path === '/api/audio/voice-config') {
          return {
            ok: true,
            stt: { mode: 'relay' },
            tts: { mode: 'relay' }
          }
        }

        if (req.path === '/api/audio/speak') {
          return { audio_base64: '', mime_type: 'audio/mpeg', ok: true }
        }

        return { ok: true, session: { id: 's-legacy' }, transport: { sdp: 'v=0\r\nans', type: 'answer' } }
      })

      setApiRequestConnection('gw-foreground')
      setApiRequestProfile('foreground-prof')

      const legacyOwner = { connectionId: null, profile: 'legacy-primary-prof' }

      // ownerScoped explicitly clears ambient connectionId rather than omitting the key
      const scoped = ownerScoped(legacyOwner)
      expect('connectionId' in scoped).toBe(true)
      expect(scoped.connectionId).toBeUndefined()
      expect(scoped.profile).toBe('legacy-primary-prof')

      // Voice Live session POST (carrying chat history + SDP) stays untagged primary
      const live = new VoiceLiveSession(silentVoiceHandlers, legacyOwner)
      await live.start([{ content: [{ text: 'private legacy history', type: 'input_text' }], role: 'user', type: 'message' }])

      const liveReq = api.mock.calls[0]![0] as Record<string, unknown>
      expect(liveReq.path).toBe('/api/audio/voice-live/session')
      expect(liveReq.profile).toBe('legacy-primary-prof')
      expect('connectionId' in liveReq).toBe(false)

      // speakText stays untagged primary
      await speakText('hello legacy', legacyOwner)
      const speakReq = api.mock.calls[1]![0] as Record<string, unknown>
      expect(speakReq.path).toBe('/api/audio/speak')
      expect(speakReq.profile).toBe('legacy-primary-prof')
      expect('connectionId' in speakReq).toBe(false)

      // voice-config stays untagged primary AND does not collide with foreground cache key
      await fetchVoiceClientConfig({ connectionId: 'gw-foreground', profile: 'legacy-primary-prof' })
      await fetchVoiceClientConfig(legacyOwner)
      expect(api).toHaveBeenCalledTimes(4)
      expect((api.mock.calls[2]![0] as Record<string, unknown>).connectionId).toBe('gw-foreground')
      expect('connectionId' in (api.mock.calls[3]![0] as Record<string, unknown>)).toBe(false)
    })

    it('pins Voice Live start scope before async WebRTC setup so mid-start gateway switches cannot redirect it', async () => {
      installSyntheticWebRTC(() => {
        setApiRequestConnection('gw-switched-mid-setup')
        setApiRequestProfile('other-prof')
      })
      const api = installSyntheticApi()

      setApiRequestConnection('gw-initial')
      setApiRequestProfile('initial-prof')

      const live = new VoiceLiveSession(silentVoiceHandlers, null)
      await live.start([])

      const req = api.mock.calls[0]![0] as Record<string, unknown>
      expect(req.connectionId).toBe('gw-initial')
      expect(req.profile).toBe('initial-prof')
    })

    it('refuses to start Voice Live when ComposerScope marks ownerUnresolved', async () => {
      installSyntheticWebRTC()
      const api = installSyntheticApi()
      setApiRequestConnection('gw-foreground')
      setApiRequestProfile('foreground-prof')

      const wrapper = ({ children }: { children: ReactNode }) => (
        <ComposerScopeProvider
          value={{ ...MAIN_COMPOSER_SCOPE, ownerUnresolved: true, target: 'tile:ambiguous' }}
        >
          {children}
        </ComposerScopeProvider>
      )

      const { result } = renderHook(
        () =>
          useVoiceLiveConversation({
            busy: false,
            consumePendingResponse: vi.fn(),
            enabled: true,
            onSubmit: vi.fn(),
            pendingResponse: () => null,
            seedHistory: () => [{ content: [{ text: 'sensitive', type: 'input_text' }], role: 'user', type: 'message' }]
          }),
        { wrapper }
      )

      await act(async () => {
        await result.current.start()
      })

      expect(api).not.toHaveBeenCalled()
      expect(result.current.status).toBe('idle')
    })

    it('aborts Voice Live before POSTing history when owner becomes unresolved across async beforeMicOpen', async () => {
      const stopTrack = vi.fn()
      const getUserMedia = vi.fn(async () => ({
        getAudioTracks: () => [{ stop: stopTrack }],
        getTracks: () => [{ stop: stopTrack }]
      }))
      installSyntheticWebRTC()
      Object.defineProperty(window.navigator, 'mediaDevices', {
        configurable: true,
        value: { getUserMedia }
      })
      const api = installSyntheticApi()
      setApiRequestConnection('local')
      setApiRequestProfile('alpha')

      const beforeMicDeferred = Promise.withResolvers<void>()
      let currentScope: ComposerScope = {
        ...MAIN_COMPOSER_SCOPE,
        connectionId: 'local',
        ownerUnresolved: false,
        profile: 'beta',
        target: 'main'
      }

      const wrapper = ({ children }: { children: ReactNode }) => (
        <ComposerScopeProvider value={currentScope}>{children}</ComposerScopeProvider>
      )

      const { rerender, result, unmount } = renderHook(
        () =>
          useVoiceLiveConversation({
            beforeMicOpen: () => beforeMicDeferred.promise,
            busy: false,
            consumePendingResponse: vi.fn(),
            enabled: true,
            onSubmit: vi.fn(),
            pendingResponse: () => null,
            seedHistory: () => [
              { content: [{ text: 'secret beta chat', type: 'input_text' }], role: 'user', type: 'message' }
            ]
          }),
        { wrapper }
      )

      let startPromise!: Promise<void>
      act(() => {
        startPromise = result.current.start()
      })

      // Ownership turns uncertain while beforeMicOpen is still pending.
      currentScope = { ...MAIN_COMPOSER_SCOPE, ownerUnresolved: true, target: 'main' }
      rerender()

      await act(async () => {
        beforeMicDeferred.resolve()
        await startPromise
      })

      expect(api).not.toHaveBeenCalled()
      expect(getUserMedia).not.toHaveBeenCalled()
      expect(result.current.status).toBe('idle')
      unmount()
    })

    it('aborts Voice Live when chat owner switches away during beforeMicOpen or WebRTC offer setup', async () => {
      const stopTrack = vi.fn()
      const offerStarted = Promise.withResolvers<void>()
      const offerDeferred = Promise.withResolvers<void>()
      const PeerConnection = class {
        addEventListener = () => undefined
        addTrack = () => undefined
        close = () => undefined
        connectionState = 'new'
        createDataChannel = () => ({
          addEventListener: () => undefined,
          close: () => undefined,
          readyState: 'open' as const,
          send: () => undefined
        })
        createOffer = async () => {
          offerStarted.resolve()
          await offerDeferred.promise

          return {}
        }
        iceGatheringState = 'complete'
        localDescription = { sdp: 'v=0\r\noffer' }
        setLocalDescription = async () => undefined
        setRemoteDescription = async () => undefined
      }
      // Minimal Audio mock intentionally omitting `pause()` to verify clean teardown.
      const originalAudio = globalThis.Audio
      Object.defineProperty(globalThis, 'Audio', {
        configurable: true,
        value: class {
          autoplay = true
          srcObject: unknown = null
          play = async () => undefined
        }
      })
      Object.defineProperty(globalThis, 'RTCPeerConnection', { configurable: true, value: PeerConnection })
      Object.defineProperty(window.navigator, 'mediaDevices', {
        configurable: true,
        value: {
          getUserMedia: async () => ({
            getAudioTracks: () => [{ stop: stopTrack }],
            getTracks: () => [{ stop: stopTrack }]
          })
        }
      })

      try {
        const api = installSyntheticApi()
        setApiRequestConnection('local')
        setApiRequestProfile('alpha')

        let currentScope: ComposerScope = {
          ...MAIN_COMPOSER_SCOPE,
          connectionId: 'local',
          ownerUnresolved: false,
          profile: 'beta',
          target: 'main'
        }

        const wrapper = ({ children }: { children: ReactNode }) => (
          <ComposerScopeProvider value={currentScope}>{children}</ComposerScopeProvider>
        )

        const { rerender, result, unmount } = renderHook(
          () =>
            useVoiceLiveConversation({
              busy: false,
              consumePendingResponse: vi.fn(),
              enabled: true,
              onSubmit: vi.fn(),
              pendingResponse: () => null,
              seedHistory: () => [
                { content: [{ text: 'beta secret', type: 'input_text' }], role: 'user', type: 'message' }
              ]
            }),
          { wrapper }
        )

        let startPromise!: Promise<void>
        act(() => {
          startPromise = result.current.start()
        })

        // Wait until getUserMedia has acquired the mic and WebRTC createOffer is in flight.
        await offerStarted.promise

        // Switch the chat owner to alpha mid-WebRTC setup before the session POST fires.
        currentScope = {
          ...MAIN_COMPOSER_SCOPE,
          connectionId: 'local',
          ownerUnresolved: false,
          profile: 'alpha',
          target: 'main'
        }
        rerender()

        await act(async () => {
          offerDeferred.resolve()
          await startPromise
        })

        expect(api).not.toHaveBeenCalled()
        expect(stopTrack).toHaveBeenCalled()
        expect(result.current.status).toBe('idle')
        unmount()
      } finally {
        Object.defineProperty(globalThis, 'Audio', { configurable: true, value: originalAudio })
      }
    })

    it('stops a late-resolving getUserMedia track when Voice Live is closed mid-permission', async () => {
      installSyntheticWebRTC()
      const stopTrack = vi.fn()
      const micDeferred = Promise.withResolvers<{ getAudioTracks: () => Array<{ stop: () => void }>; getTracks: () => Array<{ stop: () => void }> }>()
      const micRequested = Promise.withResolvers<void>()
      Object.defineProperty(window.navigator, 'mediaDevices', {
        configurable: true,
        value: {
          getUserMedia: () => {
            micRequested.resolve()

            return micDeferred.promise
          }
        }
      })
      const api = installSyntheticApi()
      setApiRequestConnection('local')
      setApiRequestProfile('beta')

      let currentScope: ComposerScope = {
        ...MAIN_COMPOSER_SCOPE,
        connectionId: 'local',
        ownerUnresolved: false,
        profile: 'beta',
        target: 'main'
      }

      const wrapper = ({ children }: { children: ReactNode }) => (
        <ComposerScopeProvider value={currentScope}>{children}</ComposerScopeProvider>
      )

      const { rerender, result, unmount } = renderHook(
        () =>
          useVoiceLiveConversation({
            busy: false,
            consumePendingResponse: vi.fn(),
            enabled: true,
            onSubmit: vi.fn(),
            pendingResponse: () => null,
            seedHistory: () => [{ content: [{ text: 'beta secret', type: 'input_text' }], role: 'user', type: 'message' }]
          }),
        { wrapper }
      )

      let startPromise!: Promise<void>
      act(() => {
        startPromise = result.current.start()
      })

      await micRequested.promise

      // Ownership turns uncertain while getUserMedia is awaiting permission (closes session first).
      currentScope = { ...MAIN_COMPOSER_SCOPE, ownerUnresolved: true, target: 'main' }
      rerender()

      await act(async () => {
        micDeferred.resolve({
          getAudioTracks: () => [{ stop: stopTrack }],
          getTracks: () => [{ stop: stopTrack }]
        })
        await startPromise
      })

      expect(api).not.toHaveBeenCalled()
      expect(stopTrack).toHaveBeenCalledTimes(1)
      expect(result.current.status).toBe('idle')
      unmount()
    })

    it('keeps explicitly owned Voice Live startup working even if foreground profile switches mid-beforeMicOpen', async () => {
      installSyntheticWebRTC()
      const api = installSyntheticApi()
      setApiRequestConnection('local')
      setApiRequestProfile('alpha')

      const beforeMicDeferred = Promise.withResolvers<void>()
      const explicitScope: ComposerScope = {
        ...MAIN_COMPOSER_SCOPE,
        connectionId: 'local',
        ownerUnresolved: false,
        profile: 'beta',
        target: 'tile:beta'
      }

      const wrapper = ({ children }: { children: ReactNode }) => (
        <ComposerScopeProvider value={explicitScope}>{children}</ComposerScopeProvider>
      )

      const { result, unmount } = renderHook(
        () =>
          useVoiceLiveConversation({
            beforeMicOpen: () => beforeMicDeferred.promise,
            busy: false,
            consumePendingResponse: vi.fn(),
            enabled: true,
            onSubmit: vi.fn(),
            pendingResponse: () => null,
            seedHistory: () => [{ content: [{ text: 'beta hello', type: 'input_text' }], role: 'user', type: 'message' }]
          }),
        { wrapper }
      )

      let startPromise!: Promise<void>
      act(() => {
        startPromise = result.current.start()
      })

      // Foreground switches to gamma, while this tile's explicit owner stays local/beta.
      setApiRequestProfile('gamma')

      await act(async () => {
        beforeMicDeferred.resolve()
        await startPromise
      })

      expect(api).toHaveBeenCalledTimes(1)
      const req = api.mock.calls[0]![0] as Record<string, unknown>
      expect(req.path).toBe('/api/audio/voice-live/session')
      expect(req.connectionId).toBe('local')
      expect(req.profile).toBe('beta')
      unmount()
    })

    it('refuses chained voice conversation and dictation startup when ownerUnresolved is true', async () => {
      const getUserMedia = vi.fn(async () => ({ getAudioTracks: () => [], getTracks: () => [] }))
      Object.defineProperty(window.navigator, 'mediaDevices', {
        configurable: true,
        value: { getUserMedia }
      })
      const api = installSyntheticApi(async () => ({ ok: true }))
      setApiRequestConnection('local')
      setApiRequestProfile('alpha')

      const wrapper = ({ children }: { children: ReactNode }) => (
        <ComposerScopeProvider value={{ ...MAIN_COMPOSER_SCOPE, ownerUnresolved: true, target: 'main' }}>
          {children}
        </ComposerScopeProvider>
      )

      const { result: convResult, unmount: unmountConv } = renderHook(
        () =>
          useVoiceConversation({
            busy: false,
            consumePendingResponse: vi.fn(),
            enabled: true,
            onSubmit: vi.fn(),
            onTranscribeAudio: vi.fn(async () => 'hello'),
            pendingResponse: () => null
          }),
        { wrapper }
      )

      const { result: recResult, unmount: unmountRec } = renderHook(
        () =>
          useVoiceRecorder({
            focusInput: vi.fn(),
            onTranscribeAudio: vi.fn(async () => 'hello'),
            onTranscript: vi.fn()
          }),
        { wrapper }
      )

      await act(async () => {
        await convResult.current.start()
        recResult.current.dictate()
      })

      expect(getUserMedia).not.toHaveBeenCalled()
      expect(api).not.toHaveBeenCalled()
      expect(convResult.current.status).toBe('idle')
      expect(recResult.current.voiceStatus).toBe('idle')
      unmountConv()
      unmountRec()
    })

    it('defers useComposerVoice live-status prefetch while ownerUnresolved is true and prefetches once resolved', async () => {
      const api = installSyntheticApi(async () => ({
        available: false,
        engines: {},
        greeting: false,
        mode: 'chained',
        model: null,
        reason: null,
        selected: 'chained',
        voice: null
      }))
      setApiRequestConnection('local')
      setApiRequestProfile('alpha')

      let currentScope: ComposerScope = { ...MAIN_COMPOSER_SCOPE, ownerUnresolved: true, target: 'tile:ambig-prefetch' }
      const wrapper = ({ children }: { children: ReactNode }) => (
        <ComposerScopeProvider value={currentScope}>{children}</ComposerScopeProvider>
      )

      const { rerender, result, unmount } = renderHook(
        () =>
          useComposerVoice({
            busy: false,
            clearDraft: vi.fn(),
            disabled: false,
            focusInput: vi.fn(),
            insertText: vi.fn(),
            onSubmit: vi.fn(async () => true),
            onTranscribeAudio: vi.fn(async () => 'hello'),
            sessionId: 'sess-ambig-prefetch',
            sessionKey: 'sess-ambig-prefetch',
            target: 'tile:ambig-prefetch'
          }),
        { wrapper }
      )

      await act(async () => {
        result.current.startConversation()
        result.current.dictate()
        await Promise.resolve()
      })

      // Mounting and triggering under ownerUnresolved emits zero ambient voice-live status or audio calls.
      expect(api).not.toHaveBeenCalled()
      expect(result.current.voiceConversationActive).toBe(false)
      expect(result.current.voiceStatus).toBe('idle')

      // Once ownership resolves, live-status prefetch runs cleanly.
      currentScope = {
        ...MAIN_COMPOSER_SCOPE,
        connectionId: 'local',
        ownerUnresolved: false,
        profile: 'alpha',
        target: 'tile:ambig-prefetch'
      }
      rerender()

      await waitFor(() =>
        expect(api).toHaveBeenCalledWith(expect.objectContaining({ path: '/api/audio/voice-live/status' }))
      )
      unmount()
    })

    it('strips cleared connectionId directly in hermesApi without letting connectionScoped override', async () => {
      const api = installSyntheticApi(async () => ({ ok: true }))
      setApiRequestConnection('gw-foreground')

      await hermesApi({ connectionId: undefined, path: '/api/audio/speak' })
      expect('connectionId' in (api.mock.calls[0]![0] as Record<string, unknown>)).toBe(false)
    })
  })

  describe('Risk 2: Tile Send/Stop/uploads follow displayed owner and refuse colliding or ambiguous overrides', () => {
    it('routes tile Send, Stop, and attachment upload to the bound runtime owner despite a colliding foreign list row', async () => {
      const storedId = 'shared-tile-sess'
      const runtimeId = 'rt-tile-bound'
      const tileRequestGateway = vi.fn(async () => ({ ok: true })) as unknown as Parameters<
        typeof useSessionTileActions
      >[0]['requestGateway']

      // No persisted tile.ownerRoute on $sessionTiles (e.g. branch child tile)
      $sessionTiles.set([{ runtimeId, storedSessionId: storedId }])
      $sessionStates.set({
        [runtimeId]: {
          ...createClientSessionState(storedId),
          owner: { connectionId: 'gw-tile-owner', profile: 'tile-agent' },
          storedSessionId: storedId
        }
      })
      // Colliding global session row from another gateway
      $sessions.set([makeSessionInfo({ connection_id: 'gw-foreign', id: storedId, profile: 'foreign-agent' })])
      const executeSlash = vi.fn(async () => undefined)
      setSessionTileDelegate({
        archiveSession: vi.fn(async () => undefined),
        branchSession: vi.fn(async () => undefined),
        branchSessionAtMessage: vi.fn(async () => true),
        deleteSession: vi.fn(async () => undefined),
        executeSlash,
        interruptSession: vi.fn(async () => undefined),
        resumeTile: vi.fn(async () => runtimeId),
        submitToSession: vi.fn(async () => ({ runtimeSessionId: runtimeId, storedSessionId: storedId })),
        updateSession: vi.fn((_id, updater) => updater($sessionStates.get()[runtimeId]!))
      })

      gatewayMocks.requestGatewayForAgent.mockResolvedValue({ ok: true, status: 'queued' })

      const scope: ComposerScope = {
        ...MAIN_COMPOSER_SCOPE,
        connectionId: 'gw-tile-owner',
        profile: 'tile-agent',
        target: `tile:${storedId}`
      }

      const { result } = renderHook(() =>
        useSessionTileActions({
          requestGateway: tileRequestGateway,
          runtimeId,
          scope,
          storedSessionId: storedId
        })
      )

      await act(async () => {
        await result.current.cancelRun()
      })

      await act(async () => {
        await result.current.steerPrompt('adjust plan', 'steer')
      })

      await act(async () => {
        await result.current.submitText('/review changes')
      })
      expect(executeSlash).toHaveBeenCalledWith('/review changes', runtimeId, expect.objectContaining({
        destination: expect.objectContaining({ owner: { connectionId: 'gw-tile-owner', profile: 'tile-agent' } }),
        storedSessionId: storedId,
        submitSlashPrompt: expect.any(Function),
        syncSlashAttachments: expect.any(Function)
      }))

      // Also exercise Send + attachment upload on the same tile: both must target gw-tile-owner, never gw-foreign
      Object.defineProperty(window, 'hermesDesktop', {
        configurable: true,
        value: { readFileDataUrl: vi.fn(async () => 'data:image/png;base64,AAAA') }
      })
      gatewayMocks.requestGatewayForAgent.mockImplementation(
        async (_conn: unknown, _profile: unknown, method: unknown) => {
          if (method === 'image.attach_bytes' || method === 'image.attach') {
            return { attached: true, path: '/staged/photo.png' }
          }

          if (method === 'prompt.submit') {
            return { admission_id: 'adm-1', status: 'started' }
          }

          return { ok: true, status: 'queued' }
        }
      )

      await act(async () => {
        await result.current.submitText('send with image', {
          attachments: [
            {
              id: 'att-1',
              kind: 'image',
              label: 'photo.png',
              mime: 'image/png',
              path: '/tmp/photo.png'
            }
          ]
        })
      })

      expect(gatewayMocks.requestGatewayForAgent).toHaveBeenCalled()
      const calledMethods = gatewayMocks.requestGatewayForAgent.mock.calls.map((c: unknown[]) => c[2])
      expect(calledMethods).toContain('session.interrupt')
      expect(calledMethods).toContain('session.steer')
      expect(calledMethods.some((m: unknown) => m === 'image.attach' || m === 'image.attach_bytes')).toBe(true)
      expect(calledMethods).toContain('prompt.submit')
      for (const call of gatewayMocks.requestGatewayForAgent.mock.calls) {
        expect(call[0]).toBe('gw-tile-owner')
        expect(call[1]).toBe('tile-agent')
      }
      expect(gatewayMocks.requestGatewayForAgent).not.toHaveBeenCalledWith(
        'gw-foreign',
        expect.anything(),
        expect.anything(),
        expect.anything(),
        expect.anything(),
        expect.anything()
      )
    })

    it('keeps a connectionless legacy primary tile on requestTileGateway instead of adopting a colliding foreign row', async () => {
      const storedId = 'shared-legacy-tile'
      const runtimeId = 'rt-legacy-tile'
      const tileRequestGateway = vi.fn(async () => ({ ok: true, status: 'queued' })) as unknown as Parameters<
        typeof useSessionTileActions
      >[0]['requestGateway']

      $sessionTiles.set([{ runtimeId, storedSessionId: storedId }])
      $sessionStates.set({
        [runtimeId]: {
          ...createClientSessionState(storedId),
          owner: 'legacy-prof',
          storedSessionId: storedId
        }
      })
      $sessions.set([makeSessionInfo({ connection_id: 'gw-foreign', id: storedId, profile: 'foreign-agent' })])
      setSessionTileDelegate({
        archiveSession: vi.fn(async () => undefined),
        branchSession: vi.fn(async () => undefined),
        branchSessionAtMessage: vi.fn(async () => true),
        deleteSession: vi.fn(async () => undefined),
        executeSlash: vi.fn(async () => undefined),
        interruptSession: vi.fn(async () => undefined),
        resumeTile: vi.fn(async () => runtimeId),
        submitToSession: vi.fn(async () => ({ runtimeSessionId: runtimeId, storedSessionId: storedId })),
        updateSession: vi.fn((_id, updater) => updater($sessionStates.get()[runtimeId]!))
      })

      const scope: ComposerScope = {
        ...MAIN_COMPOSER_SCOPE,
        connectionId: null,
        profile: 'legacy-prof',
        target: `tile:${storedId}`
      }

      expect(resolveTileActionOwner(storedId, runtimeId, scope)).toEqual({ status: 'delegate' })

      const { result } = renderHook(() =>
        useSessionTileActions({
          requestGateway: tileRequestGateway,
          runtimeId,
          scope,
          storedSessionId: storedId
        })
      )

      await act(async () => {
        await result.current.cancelRun()
      })

      expect(gatewayMocks.requestGatewayForAgent).not.toHaveBeenCalled()
      expect(tileRequestGateway).toHaveBeenCalledWith(
        'session.interrupt',
        expect.objectContaining({ session_id: runtimeId })
      )
    })

    it('refuses tile commands, uploads, and optimistic row seeding when owner is unresolved or colliding', async () => {
      const storedId = 'ambiguous-tile-sess'
      const runtimeId = 'rt-ambiguous'
      const tileRequestGateway = vi.fn(async () => ({ ok: true })) as unknown as Parameters<
        typeof useSessionTileActions
      >[0]['requestGateway']

      $sessions.set([
        makeSessionInfo({ connection_id: 'gw-a', id: storedId, profile: 'agent-a' }),
        makeSessionInfo({ connection_id: 'gw-b', id: storedId, profile: 'agent-b' })
      ])
      $sessionStates.set({
        [runtimeId]: createClientSessionState(storedId)
      })
      setSessionTileDelegate({
        archiveSession: vi.fn(async () => undefined),
        branchSession: vi.fn(async () => undefined),
        branchSessionAtMessage: vi.fn(async () => true),
        deleteSession: vi.fn(async () => undefined),
        executeSlash: vi.fn(async () => undefined),
        interruptSession: vi.fn(async () => undefined),
        resumeTile: vi.fn(async () => runtimeId),
        submitToSession: vi.fn(async () => ({ runtimeSessionId: runtimeId, storedSessionId: storedId })),
        updateSession: vi.fn((_id, updater) => updater($sessionStates.get()[runtimeId]!))
      })

      // Explicit ownerUnresolved refuses
      expect(
        resolveTileActionOwner(storedId, runtimeId, { ownerUnresolved: true })
      ).toEqual({ status: 'refused' })

      // Colliding list rows with no tile/runtime/scope owner also refuse
      expect(resolveTileActionOwner(storedId, runtimeId, MAIN_COMPOSER_SCOPE)).toEqual({ status: 'refused' })

      // listTileSessionRow refuses to seed an optimistic row when unresolved
      expect(
        listTileSessionRow({
          ownerUnresolved: true,
          preview: 'should not list',
          runtimeId,
          sessions: [],
          storedSessionId: 'fresh-unresolved'
        })
      ).toBe(false)

      const { result } = renderHook(() =>
        useSessionTileActions({
          requestGateway: tileRequestGateway,
          runtimeId,
          scope: { ...MAIN_COMPOSER_SCOPE, ownerUnresolved: true, target: `tile:${storedId}` },
          storedSessionId: storedId
        })
      )

      await act(async () => {
        await result.current.cancelRun()
      })

      await expect(
        act(async () => {
          await result.current.steerPrompt('blocked steer', 'steer')
        })
      ).rejects.toThrow(/ambiguous/i)

      expect(gatewayMocks.requestGatewayForAgent).not.toHaveBeenCalled()
      expect(gatewayMocks.requestGatewayForProfile).not.toHaveBeenCalled()
      expect(tileRequestGateway).not.toHaveBeenCalled()
    })
  })

  describe('Risk 3: History ("Show earlier"), background sync, and tool previews block cross-owner reads', () => {
    it('disables and refuses Show earlier backfill when ComposerScope marks ownerUnresolved despite a foreign tail entry', async () => {
      const api = installSyntheticApi(async () => ({
        messages: [{ content: 'foreign older row', id: 1, role: 'user', timestamp: 1 }],
        pagination: { limit: 120, offset: 120, order: 'latest', returned: 1 },
        session_id: 'shared-hist-sess'
      }))

      setConnection({ connectionId: 'local', mode: 'local' } as never)
      $activeGatewayProfile.set('alpha')
      $activeProfile.set('alpha')

      // Foreign gateway recorded a truncated tail entry for the same stored session id
      recordTranscriptTail(
        'shared-hist-sess',
        {
          messages: Array.from({ length: 120 }, (_, i) => ({
            content: `msg-${i}`,
            id: i + 100,
            role: 'user' as const,
            timestamp: i + 100
          })),
          pagination: { limit: 120, offset: 0, order: 'latest', returned: 120 }
        },
        { connectionId: 'gw-foreign', profile: 'foreign' },
        { connectionId: 'gw-foreign', profile: 'foreign' }
      )

      let capturedExpand: ((beforePrepend?: () => void) => void | Promise<boolean>) | undefined
      let capturedOlderAvailable: boolean | undefined

      function HistoryProbe() {
        const win = useTranscriptWindow()
        capturedExpand = win.expandWindow
        capturedOlderAvailable = win.olderAvailable

        return <div data-older={String(win.olderAvailable)} data-testid="hist-probe" />
      }

      const view: SessionView = {
        ...PRIMARY_SESSION_VIEW,
        $messages: atom([{ id: 'm1', parts: [], role: 'user' }] as never),
        $runtimeId: atom<string | null>('rt-unresolved'),
        $storedId: atom<string | null>('shared-hist-sess')
      }

      render(
        <ComposerScopeProvider value={{ ...MAIN_COMPOSER_SCOPE, ownerUnresolved: true, target: 'tile:shared-hist-sess' }}>
          <SessionViewProvider value={view}>
            <ChatRuntimeBoundary
              busy={false}
              onCancel={vi.fn()}
              onEdit={vi.fn()}
              onReload={vi.fn()}
              onThreadMessagesChange={vi.fn()}
              suppressMessages={false}
            >
              <HistoryProbe />
            </ChatRuntimeBoundary>
          </SessionViewProvider>
        </ComposerScopeProvider>
      )

      expect(capturedOlderAvailable).toBe(false)
      let grew: void | boolean | undefined
      await act(async () => {
        grew = await capturedExpand?.()
      })
      expect(grew).toBe(false)
      expect(api).not.toHaveBeenCalled()
    })

    it('discards an in-flight Show earlier backfill page if owner turns unresolved before response lands', async () => {
      const deferred = Promise.withResolvers<unknown>()
      const api = installSyntheticApi(() => deferred.promise)
      const updateSession = vi.fn()
      setSessionTileDelegate({
        archiveSession: vi.fn(async () => undefined),
        branchSession: vi.fn(async () => undefined),
        branchSessionAtMessage: vi.fn(async () => true),
        deleteSession: vi.fn(async () => undefined),
        executeSlash: vi.fn(async () => undefined),
        interruptSession: vi.fn(async () => undefined),
        resumeTile: vi.fn(async () => 'rt-race'),
        submitToSession: vi.fn(async () => ({ runtimeSessionId: 'rt-race', storedSessionId: 'shared-race' })),
        updateSession
      })

      setConnection({ connectionId: 'local', mode: 'local' } as never)
      $activeGatewayProfile.set('alpha')
      $activeProfile.set('alpha')
      recordTranscriptTail(
        'shared-race',
        {
          messages: Array.from({ length: 120 }, (_, i) => ({
            content: `m-${i}`,
            id: i + 100,
            role: 'user' as const,
            timestamp: i + 100
          })),
          pagination: { limit: 120, offset: 0, order: 'latest', returned: 120 }
        },
        { connectionId: 'local', profile: 'alpha' },
        { connectionId: 'local', profile: 'alpha' }
      )

      let capturedExpand: ((beforePrepend?: () => void) => void | Promise<boolean>) | undefined

      function HistoryProbe() {
        const win = useTranscriptWindow()
        capturedExpand = win.expandWindow

        return <div />
      }

      const view: SessionView = {
        ...PRIMARY_SESSION_VIEW,
        $messages: atom([{ id: 'm100', parts: [], role: 'user', rowId: 100 }] as never),
        $runtimeId: atom<string | null>('rt-race'),
        $storedId: atom<string | null>('shared-race')
      }

      const renderTree = (scope: ComposerScope) => (
        <ComposerScopeProvider value={scope}>
          <SessionViewProvider value={view}>
            <ChatRuntimeBoundary
              busy={false}
              onCancel={vi.fn()}
              onEdit={vi.fn()}
              onReload={vi.fn()}
              onThreadMessagesChange={vi.fn()}
              suppressMessages={false}
            >
              <HistoryProbe />
            </ChatRuntimeBoundary>
          </SessionViewProvider>
        </ComposerScopeProvider>
      )

      const { rerender } = render(
        renderTree({ ...MAIN_COMPOSER_SCOPE, connectionId: 'local', profile: 'alpha', target: 'tile:shared-race' })
      )

      let expandPromise!: void | Promise<boolean>
      act(() => {
        expandPromise = capturedExpand!()
      })

      await waitFor(() => expect(api).toHaveBeenCalledTimes(1))

      // Owner becomes unresolved while older-page fetch is in flight
      rerender(renderTree({ ...MAIN_COMPOSER_SCOPE, ownerUnresolved: true, target: 'tile:shared-race' }))

      deferred.resolve({
        messages: [{ content: 'older-row', id: 1, role: 'user', timestamp: 1 }],
        pagination: { limit: 120, offset: 120, order: 'latest', returned: 1 },
        session_id: 'shared-race'
      })

      const grew = await Promise.resolve(expandPromise)
      expect(grew).toBe(false)
      expect(updateSession).not.toHaveBeenCalled()
    })

    it('resolves background sync to bound runtime owner ahead of colliding list rows and refuses ambiguous collisions', async () => {
      const storedId = 'shared-bg-sess'
      const runtimeId = 'rt-bg'

      // 1. Bound runtime owner beats colliding foreign list row at index 0
      $sessions.set([
        makeSessionInfo({ connection_id: 'gw-foreign', id: storedId, profile: 'foreign' }),
        makeSessionInfo({ connection_id: 'gw-local', id: storedId, profile: 'local-agent' })
      ])
      $sessionStates.set({
        [runtimeId]: {
          ...createClientSessionState(storedId),
          owner: { connectionId: 'gw-local', profile: 'local-agent' },
          storedSessionId: storedId
        }
      })

      const bound = resolveActiveTranscriptSessionState(storedId, runtimeId)
      expect(bound).toEqual({
        session: {
          ownerRoute: { connectionId: 'gw-local', profile: 'local-agent' },
          profile: 'local-agent'
        },
        status: 'resolved'
      })
      expect(profileScopeForTranscriptSession(bound.status === 'resolved' ? bound.session : undefined)).toEqual({
        connectionId: 'gw-local',
        profile: 'local-agent'
      })

      // 2. Without bound runtime owner or tile route, same-connection colliding profiles refuse (ambiguous)
      $sessionStates.set({ [runtimeId]: createClientSessionState(storedId) })
      setConnection({ connectionId: 'local', mode: 'local' } as never)
      $sessions.set([
        makeSessionInfo({ connection_id: 'local', id: storedId, profile: 'alpha' }),
        makeSessionInfo({ connection_id: 'local', id: storedId, profile: 'beta' })
      ])

      expect(resolveActiveTranscriptSessionState(storedId, runtimeId)).toEqual({ status: 'ambiguous' })
      expect(resolveActiveTranscriptSession(storedId, runtimeId)).toBeUndefined()

      // 3. reconcileActiveTranscript performs 0 API calls when owner is ambiguous
      const api = installSyntheticApi(async () => ({ messages: [], session_id: storedId }))
      const updateSessionState = vi.fn()
      await reconcileActiveTranscript({
        activeSessionIdRef: { current: runtimeId },
        busyRef: { current: false },
        requestSequenceRef: { current: 0 },
        resolveSession: resolveActiveTranscriptSession,
        selectedStoredSessionIdRef: { current: storedId },
        signatureRef: { current: new Map() },
        updateSessionState
      })
      expect(api).not.toHaveBeenCalled()
      expect(updateSessionState).not.toHaveBeenCalled()

      // 4. Mid-flight owner change discards stale background sync response
      const deferred = Promise.withResolvers<unknown>()
      const raceApi = installSyntheticApi(() => deferred.promise)
      let currentOwner: { ownerRoute: { connectionId: string; profile: string }; profile: string } | undefined = {
        ownerRoute: { connectionId: 'gw-a', profile: 'agent-a' },
        profile: 'agent-a'
      }

      const racePromise = reconcileActiveTranscript({
        activeSessionIdRef: { current: runtimeId },
        busyRef: { current: false },
        requestSequenceRef: { current: 0 },
        resolveSession: () => currentOwner,
        selectedStoredSessionIdRef: { current: storedId },
        signatureRef: { current: new Map() },
        updateSessionState
      })

      await waitFor(() => expect(raceApi).toHaveBeenCalledTimes(1))
      currentOwner = {
        ownerRoute: { connectionId: 'gw-b', profile: 'agent-b' },
        profile: 'agent-b'
      }
      deferred.resolve({
        messages: [{ content: 'from-owner-a', id: 5, role: 'assistant', timestamp: 5 }],
        session_id: storedId
      })
      await racePromise
      expect(updateSessionState).not.toHaveBeenCalled()
    })

    it('refuses tool output Show all and Copy when owner is unresolved or colliding, and pins legacy primary reads', async () => {
      const api = installSyntheticApi(async () => ({
        message: {
          content: JSON.stringify({ exit_code: 0, output: 'LEGACY_PRIMARY_FULL_OUTPUT' }),
          id: 42,
          role: 'tool',
          timestamp: 1001,
          tool_call_id: 'call-owner-risk',
          tool_name: 'terminal'
        },
        profile: 'legacy-prof',
        session_id: 'shared-tool-sess'
      }))

      setApiRequestConnection('gw-foreground')
      setApiRequestProfile('foreground-prof')
      setSessionOwnerResolver(() => ({ connectionId: 'gw-foreign', profile: 'foreign' }))
      $selectedStoredSessionId.set('shared-tool-sess')

      // Foreign tail state exists for the same stored session id
      recordTranscriptTail(
        'shared-tool-sess',
        {
          messages: [{ content: 'x', id: 1, role: 'user', timestamp: 1 }],
          pagination: { limit: 120, offset: 0, order: 'latest', returned: 1 }
        },
        { connectionId: 'gw-foreign', profile: 'foreign' },
        { connectionId: 'gw-foreign', profile: 'foreign' }
      )

      const props = makeTruncatedToolPart(42)
      setToolDisclosureOpen(toolEntryDisclosureId('msg-owner-risk', props), true)

      // 1. ownerUnresolved refuses both Show all and Copy
      const { unmount } = render(
        <ComposerScopeProvider value={{ ...MAIN_COMPOSER_SCOPE, ownerUnresolved: true, target: 'tile:ambig' }}>
          <ToolFallback {...props} />
        </ComposerScopeProvider>
      )

      expect(screen.queryByRole('button', { name: /show all/i })).toBeNull()
      fireEvent.click(screen.getByRole('button', { name: /copy output/i }))
      expect(await screen.findByRole('button', { name: /copy failed/i })).toBeTruthy()
      expect(api).not.toHaveBeenCalled()
      expect(clipboardMocks.writeClipboardText).not.toHaveBeenCalled()
      unmount()

      // 2. Explicit legacy primary ComposerScope (connectionId: null) reads from untagged primary (never gw-foreground or gw-foreign)
      render(
        <ComposerScopeProvider
          value={{ ...MAIN_COMPOSER_SCOPE, connectionId: null, profile: 'legacy-prof', target: 'tile:legacy' }}
        >
          <ToolFallback {...props} />
        </ComposerScopeProvider>
      )

      fireEvent.click(await screen.findByRole('button', { name: /show all/i }))
      await waitFor(() => expect(screen.getByText(/LEGACY_PRIMARY_FULL_OUTPUT/)).toBeTruthy())

      expect(api).toHaveBeenCalledTimes(1)
      const toolReq = api.mock.calls[0]![0] as Record<string, unknown>
      expect(toolReq.path).toBe('/api/sessions/shared-tool-sess/messages/42?profile=legacy-prof')
      expect('connectionId' in toolReq).toBe(false)
    })

    it('marks ambiguous same-connection main chat ownerUnresolved, blocking foreground alpha, foreign tail, history, and voice', async () => {
      installSyntheticWebRTC()
      const api = installSyntheticApi()
      setConnection({ connectionId: 'local', mode: 'local' } as never)
      setApiRequestConnection('local')
      setApiRequestProfile('alpha')
      $activeGatewayProfile.set('alpha')
      $activeProfile.set('alpha')

      const storedId = 'ambig-main-sess'
      $sessions.set([
        makeSessionInfo({ connection_id: 'local', id: storedId, profile: 'alpha' }),
        makeSessionInfo({ connection_id: 'local', id: storedId, profile: 'beta' })
      ])
      recordTranscriptTail(
        storedId,
        {
          messages: [{ content: 'foreign-tail', id: 10, role: 'assistant', timestamp: 10 }],
          pagination: { has_more: true, limit: 1, next_cursor: 'cursor-foreign', offset: 0, order: 'latest', returned: 1 }
        },
        { connectionId: 'gw-foreign', profile: 'foreign' },
        { connectionId: 'gw-foreign', profile: 'foreign' }
      )

      const view: SessionView = {
        ...PRIMARY_SESSION_VIEW,
        $messages: atom(toChatMessages([{ content: 'local-view', id: 1, role: 'user', timestamp: 1 }])),
        $runtimeId: atom<string | null>('rt-main-ambig'),
        $storedId: atom<string | null>(storedId)
      }

      let observedWindow!: ReturnType<typeof useTranscriptWindow>
      let observedScope!: ComposerScope
      let voiceHandle!: ReturnType<typeof useVoiceLiveConversation>

      function MainAmbiguityProbe() {
        observedWindow = useTranscriptWindow()
        observedScope = useComposerScope()
        voiceHandle = useVoiceLiveConversation({
          busy: false,
          consumePendingResponse: vi.fn(),
          enabled: true,
          onSubmit: vi.fn(),
          pendingResponse: () => null,
          seedHistory: () => [{ content: [{ text: 'ambig history', type: 'input_text' }], role: 'user', type: 'message' }]
        })

        return (
          <div
            data-connection={observedScope.connectionId ?? ''}
            data-older={String(observedWindow.olderAvailable)}
            data-profile={observedScope.profile ?? ''}
            data-testid="main-ambig-probe"
            data-unresolved={String(Boolean(observedScope.ownerUnresolved))}
            data-window-unresolved={String(Boolean(observedWindow.ownerUnresolved))}
          />
        )
      }

      render(
        <SessionViewProvider value={view}>
          <ChatRuntimeBoundary
            busy={false}
            onCancel={vi.fn()}
            onEdit={vi.fn()}
            onReload={vi.fn()}
            onThreadMessagesChange={vi.fn()}
            suppressMessages={false}
          >
            <MainAmbiguityProbe />
          </ChatRuntimeBoundary>
        </SessionViewProvider>
      )

      const probe = screen.getByTestId('main-ambig-probe')
      expect(probe.dataset.unresolved).toBe('true')
      expect(probe.dataset.windowUnresolved).toBe('true')
      expect(probe.dataset.connection).toBe('')
      expect(probe.dataset.profile).toBe('')
      expect(probe.dataset.older).toBe('false')

      let grew: boolean | void = undefined
      await act(async () => {
        grew = await observedWindow.expandWindow()
        await observedWindow.revealRow(1, new AbortController().signal)
        await voiceHandle.start()
      })

      expect(grew).toBe(false)
      expect(api).not.toHaveBeenCalled()

      // Competing hints on the same connection also stay ownerUnresolved (foreground alpha must not win).
      act(() => {
        setSessionOwnerHint(storedId, { connectionId: 'local', profile: 'alpha' })
        setSessionOwnerHint(storedId, { connectionId: 'local', profile: 'beta' })
      })

      expect(probe.dataset.unresolved).toBe('true')
      expect(probe.dataset.windowUnresolved).toBe('true')
      expect(probe.dataset.profile).toBe('')

      // Disambiguating with a single same-connection hint restores confirmed ownership.
      act(() => {
        _resetSessionOwnerHintsForTests({ storage: true })
        setSessionOwnerHint(storedId, { connectionId: 'local', profile: 'beta' })
      })

      expect(probe.dataset.unresolved).toBe('false')
      expect(probe.dataset.windowUnresolved).toBe('false')
      expect(probe.dataset.connection).toBe('local')
      expect(probe.dataset.profile).toBe('beta')
    })

    it('keeps an unscoped unambiguous main chat from adopting a foreign gateway transcript tail', () => {
      setConnection({ connectionId: 'local', mode: 'local' } as never)
      $activeGatewayProfile.set('alpha')
      $activeProfile.set('alpha')

      const storedId = 'unlisted-main-sess'
      // Only a foreign gateway recorded a truncated tail for this id.
      recordTranscriptTail(
        storedId,
        {
          messages: [{ content: 'foreign-only', id: 20, role: 'assistant', timestamp: 20 }],
          pagination: { has_more: true, limit: 1, next_cursor: 'cursor-foreign', offset: 0, order: 'latest', returned: 1 }
        },
        { connectionId: 'gw-foreign', profile: 'foreign' },
        { connectionId: 'gw-foreign', profile: 'foreign' }
      )

      const view: SessionView = {
        ...PRIMARY_SESSION_VIEW,
        $messages: atom(toChatMessages([{ content: 'local-only', id: 1, role: 'user', timestamp: 1 }])),
        $runtimeId: atom<string | null>('rt-unlisted'),
        $storedId: atom<string | null>(storedId)
      }

      function TailProbe() {
        const win = useTranscriptWindow()

        return <div data-older={String(win.olderAvailable)} data-testid="tail-probe" />
      }

      render(
        <SessionViewProvider value={view}>
          <ChatRuntimeBoundary
            busy={false}
            onCancel={vi.fn()}
            onEdit={vi.fn()}
            onReload={vi.fn()}
            onThreadMessagesChange={vi.fn()}
            suppressMessages={false}
          >
            <TailProbe />
          </ChatRuntimeBoundary>
        </SessionViewProvider>
      )

      expect(screen.getByTestId('tail-probe').dataset.older).toBe('false')

      // Recording a tail for the active (local, alpha) scope still enables Show earlier.
      act(() => {
        recordTranscriptTail(
          storedId,
          {
            messages: [{ content: 'local-tail', id: 15, role: 'assistant', timestamp: 15 }],
            pagination: { has_more: true, limit: 1, next_cursor: 'cursor-local', offset: 0, order: 'latest', returned: 1 }
          },
          { connectionId: 'local', profile: 'alpha' },
          { connectionId: 'local', profile: 'alpha' }
        )
      })

      expect(screen.getByTestId('tail-probe').dataset.older).toBe('true')
    })

    it('routes passive reconcileTileTranscripts via bound runtime owner despite colliding bot B and defers ambiguous tiles', async () => {
      const storedId = 'tile-shared-id'
      const runtimeA = 'rt-A'
      const runtimeAmbig = 'rt-ambig'
      const runtimeLegacy = 'rt-legacy'

      setConnection({ connectionId: 'local', mode: 'local' } as never)
      setApiRequestConnection('gw-B')
      setApiRequestProfile('bot-B')
      // Poison bare-ID fallback to point at colliding bot B.
      setSessionOwnerResolver(() => ({ connectionId: 'gw-B', profile: 'bot-B' }))

      // Colliding list row for bot B, while tile rt-A has NO tile.ownerRoute but IS bound in $sessionStates.
      $sessions.set([makeSessionInfo({ connection_id: 'gw-B', id: storedId, profile: 'bot-B' })])
      $sessionStates.set({
        [runtimeA]: {
          ...createClientSessionState(storedId),
          owner: { connectionId: 'gw-A', profile: 'bot-A' },
          storedSessionId: storedId
        }
      })
      $sessionTiles.set([{ runtimeId: runtimeA, storedSessionId: storedId }])

      expect(resolveTileTranscriptOwner({ runtimeId: runtimeA, storedSessionId: storedId })).toEqual({
        session: {
          ownerRoute: { connectionId: 'gw-A', profile: 'bot-A' },
          profile: 'bot-A'
        },
        status: 'resolved'
      })

      const api = installSyntheticApi(async () => ({
        messages: [{ content: 'from-bot-A', id: 1, role: 'assistant', timestamp: 1 }],
        pagination: { limit: 120, offset: 0, order: 'latest', returned: 1 },
        session_id: storedId
      }))
      const updateSessionState = vi.fn((_id, updater) => updater(createClientSessionState(storedId)))

      await reconcileTileTranscripts({
        requestSequenceRef: { current: 0 },
        signatureRef: { current: new Map() },
        updateSessionState
      })

      expect(api).toHaveBeenCalledTimes(1)
      const reqA = api.mock.calls[0]![0] as Record<string, unknown>
      expect(reqA.connectionId).toBe('gw-A')
      expect(reqA.profile).toBe('bot-A')
      expect(updateSessionState).toHaveBeenCalledTimes(1)

      // 2. Ambiguous tile without tile.ownerRoute or bound runtime owner defers (0 reads, 0 writes).
      api.mockClear()
      updateSessionState.mockClear()
      $sessions.set([
        makeSessionInfo({ connection_id: 'local', id: 'tile-ambig-id', profile: 'alpha' }),
        makeSessionInfo({ connection_id: 'local', id: 'tile-ambig-id', profile: 'beta' })
      ])
      $sessionStates.set({ [runtimeAmbig]: createClientSessionState('tile-ambig-id') })
      $sessionTiles.set([{ runtimeId: runtimeAmbig, storedSessionId: 'tile-ambig-id' }])

      expect(resolveTileTranscriptOwner({ runtimeId: runtimeAmbig, storedSessionId: 'tile-ambig-id' })).toEqual({
        status: 'ambiguous'
      })

      await reconcileTileTranscripts({
        requestSequenceRef: { current: 0 },
        signatureRef: { current: new Map() },
        updateSessionState
      })

      expect(api).not.toHaveBeenCalled()
      expect(updateSessionState).not.toHaveBeenCalled()

      // 3. Mid-flight bound-owner change discards the stale tile transcript response.
      const deferred = Promise.withResolvers<unknown>()
      const raceApi = installSyntheticApi(() => deferred.promise)
      $sessions.set([makeSessionInfo({ connection_id: 'gw-B', id: storedId, profile: 'bot-B' })])
      $sessionStates.set({
        [runtimeA]: {
          ...createClientSessionState(storedId),
          owner: { connectionId: 'gw-A', profile: 'bot-A' },
          storedSessionId: storedId
        }
      })
      $sessionTiles.set([{ runtimeId: runtimeA, storedSessionId: storedId }])

      const racePromise = reconcileTileTranscripts({
        requestSequenceRef: { current: 0 },
        signatureRef: { current: new Map() },
        updateSessionState
      })

      await waitFor(() => expect(raceApi).toHaveBeenCalledTimes(1))
      $sessionStates.set({
        [runtimeA]: {
          ...createClientSessionState(storedId),
          owner: { connectionId: 'gw-C', profile: 'bot-C' },
          storedSessionId: storedId
        }
      })
      deferred.resolve({
        messages: [{ content: 'stale-bot-A', id: 2, role: 'assistant', timestamp: 2 }],
        pagination: { limit: 120, offset: 0, order: 'latest', returned: 1 },
        session_id: storedId
      })
      await racePromise
      expect(updateSessionState).not.toHaveBeenCalled()

      // 4. Connectionless legacy primary bound runtime owner stays untagged (never gw-B).
      $primaryGatewayRoute.set({ connectionId: null, mode: 'remote' })
      setConnection({ connectionId: '', mode: 'remote' } as never)
      const legacyApi = installSyntheticApi(async () => ({
        messages: [{ content: 'from-legacy', id: 3, role: 'assistant', timestamp: 3 }],
        pagination: { limit: 120, offset: 0, order: 'latest', returned: 1 },
        session_id: 'tile-legacy-id'
      }))
      $sessionStates.set({
        [runtimeLegacy]: {
          ...createClientSessionState('tile-legacy-id'),
          owner: 'legacy-prof',
          storedSessionId: 'tile-legacy-id'
        }
      })
      $sessionTiles.set([{ runtimeId: runtimeLegacy, storedSessionId: 'tile-legacy-id' }])

      await reconcileTileTranscripts({
        requestSequenceRef: { current: 0 },
        signatureRef: { current: new Map() },
        updateSessionState
      })

      expect(legacyApi).toHaveBeenCalledTimes(1)
      const legacyReq = legacyApi.mock.calls[0]![0] as Record<string, unknown>
      expect(legacyReq.profile).toBe('legacy-prof')
      expect('connectionId' in legacyReq).toBe(false)
      expect(updateSessionState).toHaveBeenCalledTimes(1)
    })
  })
})
