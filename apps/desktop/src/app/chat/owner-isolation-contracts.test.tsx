// @vitest-environment jsdom
import { LOCAL_CONNECTION_ID } from '@hermes/shared'
import { act, cleanup, render, renderHook, screen, waitFor } from '@testing-library/react'
import { atom } from 'nanostores'
import { MemoryRouter } from 'react-router'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

const mocks = vi.hoisted(() => ({
  getLatestSessionMessages: vi.fn(),
  getOlderSessionMessages: vi.fn(),
  hermesApi: vi.fn(),
  hermesApiAs: vi.fn(),
  overviewAgentScreen: vi.fn((props: { connectionId: null | string; profile: string }) => (
    <div data-connection={props.connectionId ?? ''} data-profile={props.profile} data-testid="overview-screen" />
  ))
}))

vi.mock('@/api/client', async importOriginal => {
  const actual = await importOriginal<Record<string, unknown>>()

  return {
    ...actual,
    hermesApi: (...args: unknown[]) => mocks.hermesApi(...args),
    hermesApiAs: (...args: unknown[]) => mocks.hermesApiAs(...args)
  }
})

vi.mock('@/hermes', async importOriginal => {
  const actual = await importOriginal<Record<string, unknown>>()

  return {
    ...actual,
    getLatestSessionMessages: (...args: unknown[]) => mocks.getLatestSessionMessages(...args),
    getOlderSessionMessages: (...args: unknown[]) => mocks.getOlderSessionMessages(...args),
    hermesApi: (...args: unknown[]) => mocks.hermesApi(...args),
    hermesApiAs: (...args: unknown[]) => mocks.hermesApiAs(...args)
  }
})

vi.mock('@/app/chat/sidebar/portal/portal-agent-screen', async importOriginal => {
  const actual = await importOriginal<Record<string, unknown>>()

  return {
    ...actual,
    OverviewAgentScreen: (props: { connectionId: null | string; profile: string }) => mocks.overviewAgentScreen(props)
  }
})

vi.mock('@/components/pane-shell/pane-visibility', () => ({
  usePaneVisible: () => true
}))

import { setApiRequestConnection, setApiRequestProfile } from '@/api/client'
import { ChatRuntimeBoundary } from '@/app/chat'
import { ComposerScopeProvider, MAIN_COMPOSER_SCOPE, useComposerScope } from '@/app/chat/composer/scope'
import { useChatItems } from '@/app/chat/items/use-chat-items'
import { PRIMARY_SESSION_VIEW, SessionViewProvider } from '@/app/chat/session-view'
import { useChatOwner } from '@/app/chat/use-chat-owner'
import {
  hydrateStoredSessionTranscript,
  reconcileActiveTranscript,
  reconcileTileTranscripts,
  resolveActiveTranscriptSession,
  resolveTranscriptHydrationTarget
} from '@/app/contrib/hooks/use-background-sync'
import { OverviewPane } from '@/app/redesign/overview-pane'
import { useTranscriptPeerSync } from '@/app/session/hooks/use-transcript-peer-sync'
import { useMediaPlaybackSrc } from '@/hooks/use-media-playback-src'
import { createClientSessionState } from '@/lib/chat-runtime'
import { resolveMediaDisplaySrc, resolveMediaPlaybackSrc } from '@/lib/media'
import { clearVoiceClientConfigCache, fetchVoiceClientConfigFor } from '@/lib/voice-client-direct'
import { VoiceLiveSession } from '@/lib/voice-live'
import { playSpeechText, stopVoicePlayback } from '@/lib/voice-playback'
import { $primaryGatewayRoute } from '@/store/gateway-primary-route'
import { $itemIndex, _resetItemIndexForTests, ownerKeyOf } from '@/store/item-index'
import { $activeGatewayProfile, $activeProfile, $profiles } from '@/store/profile'
import {
  $activeSessionId,
  $messages,
  $selectedStoredSessionId,
  $sessions,
  _resetSessionOwnerHintsForTests,
  setConnection,
  setSelectedStoredSessionId,
  setSessionOwnerHint,
  setSessions
} from '@/store/session'
import { $sessionTiles, clearAllSessionStates, publishSessionState } from '@/store/session-states'
import { makeSessionInfo } from '@/test/session-info'

function ScopeProbe() {
  const scope = useComposerScope()

  return (
    <div
      data-connection={scope.connectionId ?? ''}
      data-profile={scope.profile ?? ''}
      data-testid="scope-probe"
      data-unresolved={String(Boolean(scope.ownerUnresolved))}
    />
  )
}

describe('Desktop profile-isolation contracts (inert local fixtures)', () => {
  const originalDesktop = window.hermesDesktop
  const originalRTCPeerConnection = globalThis.RTCPeerConnection
  const originalAudio = globalThis.Audio

  beforeEach(() => {
    vi.clearAllMocks()
    clearVoiceClientConfigCache()
    stopVoicePlayback()
    _resetSessionOwnerHintsForTests({ storage: true })
    _resetItemIndexForTests()
    clearAllSessionStates()
    $sessionTiles.set([])
    $sessions.set([])
    $messages.set([])
    $activeSessionId.set(null)
    $selectedStoredSessionId.set(null)
    $primaryGatewayRoute.set({ connectionId: 'conn-1', mode: 'remote' })
    $activeGatewayProfile.set('alpha')
    $activeProfile.set('alpha')
    $profiles.set([
      { display_name: 'Alpha', is_default: false, name: 'alpha' },
      { display_name: 'Beta', is_default: false, name: 'beta' }
    ] as never)
    setApiRequestConnection('conn-1')
    setApiRequestProfile('alpha')
    setConnection({
      baseUrl: 'https://fg.example.test',
      connectionId: 'conn-1',
      mode: 'remote',
      profile: 'alpha'
    } as never)
  })

  afterEach(() => {
    cleanup()
    window.hermesDesktop = originalDesktop
    globalThis.RTCPeerConnection = originalRTCPeerConnection
    globalThis.Audio = originalAudio
    clearVoiceClientConfigCache()
    stopVoicePlayback()
    _resetSessionOwnerHintsForTests({ storage: true })
    _resetItemIndexForTests()
    clearAllSessionStates()
    $sessionTiles.set([])
    $sessions.set([])
    $messages.set([])
    $activeSessionId.set(null)
    $selectedStoredSessionId.set(null)
    $primaryGatewayRoute.set({ connectionId: null, mode: null })
    $activeGatewayProfile.set('default')
    $activeProfile.set('default')
    $profiles.set([])
    setApiRequestConnection(null)
    setApiRequestProfile(null)
    setConnection(null)
  })

  describe('1. Overview & useChatItems ownership contracts', () => {
    it('defers on ambiguous chat owner: hides foreign items, omits OverviewAgentScreen, and disables New routine', () => {
      const ownerKey = ownerKeyOf('conn-1')
      $sessions.set([
        makeSessionInfo({ connection_id: 'conn-1', id: 'shared-ov', profile: 'alpha', title: 'Alpha shared' }),
        makeSessionInfo({ connection_id: 'conn-1', id: 'shared-ov', profile: 'beta', title: 'Beta shared' })
      ])
      $itemIndex.set({
        [ownerKey]: {
          error: null,
          snapshot: {
            chats: {
              'beta::shared-ov': {
                items: [
                  {
                    id: 'secret-file-1',
                    kind: 'file',
                    label: 'beta-secret.pdf',
                    value: '/home/beta/beta-secret.pdf'
                  }
                ],
                profile: 'beta',
                sessionId: 'shared-ov',
                title: 'Beta shared',
                updatedAt: 100
              }
            },
            version: 1
          },
          status: 'ready'
        } as never
      })

      const { result } = renderHook(() => {
        const owner = useChatOwner('shared-ov')
        const items = useChatItems('shared-ov', owner)

        return { items, owner }
      })

      expect(result.current.owner.ambiguous).toBe(true)
      expect(result.current.owner.profile).toBeUndefined()
      expect(result.current.items.files).toEqual([])
      expect(result.current.items.total).toBe(0)

      setSelectedStoredSessionId('shared-ov')
      render(
        <MemoryRouter>
          <OverviewPane />
        </MemoryRouter>
      )

      expect(screen.queryByText('beta-secret.pdf')).toBeNull()
      expect(screen.queryByTestId('overview-screen')).toBeNull()
      expect(mocks.overviewAgentScreen).not.toHaveBeenCalled()
      expect(screen.queryByRole('button', { name: /New routine/i })).toBeNull()
    })

    it('keeps unambiguous explicitly owned Overview & chat items functional', () => {
      const ownerKey = ownerKeyOf('conn-1')
      $sessions.set([
        makeSessionInfo({ connection_id: 'conn-1', id: 'owned-ov', profile: 'beta', title: 'Beta owned' })
      ])
      $itemIndex.set({
        [ownerKey]: {
          error: null,
          snapshot: {
            chats: {
              'beta::owned-ov': {
                items: [
                  {
                    id: 'beta-file-1',
                    kind: 'file',
                    label: 'beta-report.pdf',
                    value: '/home/beta/beta-report.pdf'
                  }
                ],
                profile: 'beta',
                sessionId: 'owned-ov',
                title: 'Beta owned',
                updatedAt: 100
              }
            },
            version: 1
          },
          status: 'ready'
        } as never
      })

      const { result } = renderHook(() => {
        const owner = useChatOwner('owned-ov')
        const items = useChatItems('owned-ov', owner)

        return { items, owner }
      })

      expect(result.current.owner.ambiguous).toBeUndefined()
      expect(result.current.owner.profile).toBe('beta')
      expect(result.current.items.files.map(file => file.label)).toEqual(['beta-report.pdf'])

      setSelectedStoredSessionId('owned-ov')
      render(
        <MemoryRouter>
          <OverviewPane />
        </MemoryRouter>
      )

      expect(screen.getByText('beta-report.pdf')).toBeTruthy()
      const screenEl = screen.getByTestId('overview-screen')
      expect(screenEl.dataset.connection).toBe('conn-1')
      expect(screenEl.dataset.profile).toBe('beta')
    })
  })

  describe('2. Post-turn hydration & peer sync ambiguity contracts', () => {
    it('defers post-turn hydration and peer sync when ownership is ambiguous', async () => {
      $sessions.set([
        makeSessionInfo({ connection_id: 'conn-1', id: 'shared-hyd', profile: 'alpha', title: 'Alpha hyd' }),
        makeSessionInfo({ connection_id: 'conn-1', id: 'shared-hyd', profile: 'beta', title: 'Beta hyd' })
      ])
      publishSessionState('rt-shared', createClientSessionState('shared-hyd'))
      mocks.getLatestSessionMessages.mockResolvedValue({
        messages: [{ content: 'foreign-reply', id: 1, role: 'assistant', timestamp: 1 }],
        session_id: 'shared-hyd'
      })

      const target = resolveTranscriptHydrationTarget('shared-hyd', 'rt-shared')
      expect(target.status).toBe('ambiguous')

      const updateSessionState = vi.fn()
      // Even a direct unscoped hydrate call must refuse on ambiguity.
      await hydrateStoredSessionTranscript({
        attempts: 1,
        runtimeSessionId: 'rt-shared',
        storedProfile: undefined,
        storedSessionId: 'shared-hyd',
        updateSessionState
      })

      expect(mocks.getLatestSessionMessages).not.toHaveBeenCalled()
      expect(updateSessionState).not.toHaveBeenCalled()

      // Peer-window broadcast for the same ambiguous session must also defer.
      const activeSessionIdRef = { current: 'rt-shared' as string | null }
      const busyRef = { current: false }
      const selectedStoredSessionIdRef = { current: 'shared-hyd' as string | null }

      renderHook(() =>
        useTranscriptPeerSync({
          activeSessionIdRef,
          busyRef,
          selectedStoredSessionIdRef,
          updateSessionState
        })
      )

      const peerChannel = new BroadcastChannel('hermes:transcript')
      act(() => {
        peerChannel.postMessage({ connectionId: 'conn-1', profile: 'alpha', sessionId: 'shared-hyd' })
      })
      await new Promise(resolve => setTimeout(resolve, 20))
      peerChannel.close()

      expect(mocks.getLatestSessionMessages).not.toHaveBeenCalled()
      expect(updateSessionState).not.toHaveBeenCalled()
    })

    it('allows post-turn hydration for an explicitly bound owner and rejects mid-flight owner loss', async () => {
      $sessions.set([
        makeSessionInfo({ connection_id: 'conn-1', id: 'shared-hyd', profile: 'alpha', title: 'Alpha hyd' }),
        makeSessionInfo({ connection_id: 'conn-1', id: 'shared-hyd', profile: 'beta', title: 'Beta hyd' })
      ])
      const boundState = {
        ...createClientSessionState('shared-hyd'),
        owner: { connectionId: 'conn-1', profile: 'beta' }
      }
      publishSessionState('rt-bound', boundState)

      const target = resolveTranscriptHydrationTarget('shared-hyd', 'rt-bound')
      expect(target.status).toBe('ready')

      if (target.status !== 'ready') {
        throw new Error('expected ready hydration target')
      }

      expect(target.skipOwnerPin).toBe(true)
      expect(target.storedProfile).toEqual({ connectionId: 'conn-1', profile: 'beta' })

      mocks.getLatestSessionMessages.mockResolvedValueOnce({
        messages: [{ content: 'beta-owned-reply', id: 10, role: 'assistant', timestamp: 10 }],
        session_id: 'shared-hyd'
      })

      const updateSessionState = vi.fn((_id, updater) => updater(boundState))
      await hydrateStoredSessionTranscript({
        attempts: 1,
        isOwnerStillConfirmed: target.isOwnerStillConfirmed,
        runtimeSessionId: 'rt-bound',
        skipOwnerPin: target.skipOwnerPin,
        storedProfile: target.storedProfile,
        storedSessionId: 'shared-hyd',
        updateSessionState
      })

      expect(mocks.getLatestSessionMessages).toHaveBeenCalledTimes(1)
      expect(mocks.getLatestSessionMessages).toHaveBeenCalledWith(
        'shared-hyd',
        { connectionId: 'conn-1', profile: 'beta' },
        expect.objectContaining({ skipOwnerPin: true })
      )
      expect(updateSessionState).toHaveBeenCalledTimes(1)

      // Mid-flight loss of bound owner must drop the response without grafting.
      const deferred = Promise.withResolvers<unknown>()
      mocks.getLatestSessionMessages.mockReturnValueOnce(deferred.promise)
      const secondUpdate = vi.fn()
      const inflight = hydrateStoredSessionTranscript({
        attempts: 1,
        isOwnerStillConfirmed: target.isOwnerStillConfirmed,
        runtimeSessionId: 'rt-bound',
        skipOwnerPin: target.skipOwnerPin,
        storedProfile: target.storedProfile,
        storedSessionId: 'shared-hyd',
        updateSessionState: secondUpdate
      })

      await Promise.resolve()
      publishSessionState('rt-bound', createClientSessionState('shared-hyd'))
      deferred.resolve({
        messages: [{ content: 'stale-reply', id: 11, role: 'assistant', timestamp: 11 }],
        session_id: 'shared-hyd'
      })
      await inflight

      expect(secondUpdate).not.toHaveBeenCalled()
    })
  })

  describe('3. Voice config cache namespace isolation', () => {
    it('keeps explicit local and legacy remote primary (connectionId: null) in distinct cache namespaces', async () => {
      mocks.hermesApiAs.mockImplementation(async (owner: { connectionId: null | string; profile: null | string }) => ({
        ok: true,
        stt: {
          api_key: owner.connectionId === 'local' ? 'k-local' : 'k-remote',
          base_url: owner.connectionId === 'local' ? 'https://local.test/stt' : 'https://remote.test/stt',
          language: null,
          mode: 'direct',
          model: 'whisper-1',
          provider: 'openai',
          wire: 'openai-multipart'
        },
        tts: { mode: 'relay' }
      }))

      const localCfg = await fetchVoiceClientConfigFor({ connectionId: 'local', profile: 'default' })
      const legacyRemoteCfg = await fetchVoiceClientConfigFor({ connectionId: null, profile: 'default' })

      expect(mocks.hermesApiAs).toHaveBeenCalledTimes(2)
      expect(localCfg?.stt.mode === 'direct' ? localCfg.stt.base_url : null).toBe('https://local.test/stt')
      expect(legacyRemoteCfg?.stt.mode === 'direct' ? legacyRemoteCfg.stt.base_url : null).toBe('https://remote.test/stt')

      // Subsequent reads within TTL hit each namespace's own cache independently.
      const localCached = await fetchVoiceClientConfigFor({ connectionId: 'local', profile: 'default' })
      const legacyCached = await fetchVoiceClientConfigFor({ connectionId: null, profile: 'default' })

      expect(mocks.hermesApiAs).toHaveBeenCalledTimes(2)
      expect(localCached?.stt.mode === 'direct' ? localCached.stt.base_url : null).toBe('https://local.test/stt')
      expect(legacyCached?.stt.mode === 'direct' ? legacyCached.stt.base_url : null).toBe('https://remote.test/stt')
    })
  })

  describe('4. Native Electron media & explicit owner isolation', () => {
    it('honors explicit tile owner across remote/local foregrounds and rejects foreign bare-ID collisions', async () => {
      window.hermesDesktop = { api: vi.fn() } as never
      setConnection({
        baseUrl: 'https://fg.example.test',
        connectionId: 'gw-foreground',
        mode: 'remote',
        profile: 'alpha'
      } as never)

      // Explicit remote tile owner wins over foreground remote connection.
      const remoteTileUrl = await resolveMediaPlaybackSrc('/tmp/secret.mp3', {
        connectionId: 'gw-tile',
        profile: 'beta'
      })
      expect(remoteTileUrl).toBe('hermes-media://remote/%2Ftmp%2Fsecret.mp3?connectionId=gw-tile&profile=beta')

      // Explicit local tile routes through main's owner resolver with connectionId=local
      // (supporting profile SSH/URL overrides) and never leaks the remote foreground owner.
      const localTileUrl = await resolveMediaPlaybackSrc('/tmp/local.mp3', {
        connectionId: LOCAL_CONNECTION_ID,
        profile: 'default'
      })
      expect(localTileUrl).toBe('hermes-media://remote/%2Ftmp%2Flocal.mp3?connectionId=local&profile=default')

      // Explicit legacy connectionless primary omits foreground connectionId.
      const legacyUrl = await resolveMediaPlaybackSrc('/tmp/legacy.mp3', {
        connectionId: null,
        profile: 'beta'
      })
      expect(legacyUrl).toBe('hermes-media://remote/%2Ftmp%2Flegacy.mp3?profile=beta')

      // Unscoped foreground remote playback still works normally.
      const fgUrl = await resolveMediaPlaybackSrc('/tmp/fg.mp3')
      expect(fgUrl).toBe('hermes-media://remote/%2Ftmp%2Ffg.mp3?connectionId=gw-foreground&profile=alpha')

      // Remote tile over a local foreground still routes to remote stream proxy.
      setConnection({ connectionId: LOCAL_CONNECTION_ID, mode: 'local', profile: 'default' } as never)
      const remoteOverLocalUrl = await resolveMediaPlaybackSrc('/tmp/remote.mp3', {
        connectionId: 'gw-tile',
        profile: 'beta'
      })
      expect(remoteOverLocalUrl).toBe('hermes-media://remote/%2Ftmp%2Fremote.mp3?connectionId=gw-tile&profile=beta')

      // Bare-ID session hint on another connection must not override explicit tile owner.
      setSessionOwnerHint('shared-media-sess', { connectionId: 'gw-foreign', profile: 'alpha' })
      mocks.hermesApi.mockResolvedValue({ dataUrl: 'data:image/png;base64,AA==' })

      const imgSrc = await resolveMediaDisplaySrc(
        '/tmp/tile-img.png',
        { connectionId: 'gw-tile', profile: 'beta' },
        'shared-media-sess'
      )
      expect(imgSrc).toBe('data:image/png;base64,AA==')
      expect(mocks.hermesApi).toHaveBeenCalledWith({
        connectionId: 'gw-tile',
        path: '/api/fs/read-data-url?path=%2Ftmp%2Ftile-img.png',
        profile: 'beta'
      })

      const clipSrc = await resolveMediaPlaybackSrc(
        '/tmp/tile-clip.mp3',
        { connectionId: 'gw-tile', profile: 'beta' },
        'shared-media-sess'
      )
      expect(clipSrc).toBe('hermes-media://remote/%2Ftmp%2Ftile-clip.mp3?connectionId=gw-tile&profile=beta')
    })

    it('keeps useMediaPlaybackSrc deferred when ownerUnresolved and preserves explicit connectionId: null on native Electron', async () => {
      window.hermesDesktop = { api: vi.fn() } as never
      setConnection({
        baseUrl: 'https://fg.example.test',
        connectionId: 'gw-foreground',
        mode: 'remote',
        profile: 'alpha'
      } as never)

      const unresolved = renderHook(() => useMediaPlaybackSrc('/tmp/blocked.mp3'), {
        wrapper: ({ children }) => (
          <ComposerScopeProvider value={{ ...MAIN_COMPOSER_SCOPE, ownerUnresolved: true }}>
            {children}
          </ComposerScopeProvider>
        )
      })
      await new Promise(resolve => setTimeout(resolve, 10))
      expect(unresolved.result.current.src).toBe('')
      unresolved.unmount()

      const legacy = renderHook(() => useMediaPlaybackSrc('/tmp/legacy-hook.mp3'), {
        wrapper: ({ children }) => (
          <ComposerScopeProvider value={{ ...MAIN_COMPOSER_SCOPE, connectionId: null, profile: 'beta' }}>
            {children}
          </ComposerScopeProvider>
        )
      })
      // Playback resolves asynchronously; a fixed delay can expire before React commits.
      await waitFor(() => expect(legacy.result.current.src).not.toBe(''))
      expect(legacy.result.current.src).toBe('hermes-media://remote/%2Ftmp%2Flegacy-hook.mp3?profile=beta')
    })
  })

  describe('5. Active & passive transcript refresh owner-pin isolation', () => {
    it('passes skipOwnerPin on untagged active rows and discards reads if foreground connection shifts mid-flight', async () => {
      $sessions.set([makeSessionInfo({ id: 'untagged-sess', profile: 'alpha', title: 'Alpha untagged' })])
      setSessionOwnerHint('untagged-sess', { connectionId: 'gw-foreign', profile: 'beta' })
      const initialState = createClientSessionState('untagged-sess')
      publishSessionState('rt-untagged', initialState)
      mocks.getLatestSessionMessages.mockResolvedValueOnce({
        messages: [{ content: 'alpha-msg', id: 1, role: 'assistant', timestamp: 1 }],
        session_id: 'untagged-sess'
      })

      const updateSessionState = vi.fn((_id, updater) => updater(initialState))
      await reconcileActiveTranscript({
        activeSessionIdRef: { current: 'rt-untagged' },
        busyRef: { current: false },
        requestSequenceRef: { current: 0 },
        resolveSession: resolveActiveTranscriptSession,
        selectedStoredSessionIdRef: { current: 'untagged-sess' },
        signatureRef: { current: new Map<string, string>() },
        updateSessionState
      })

      expect(mocks.getLatestSessionMessages).toHaveBeenCalledTimes(1)
      expect(mocks.getLatestSessionMessages).toHaveBeenCalledWith(
        'untagged-sess',
        'alpha',
        expect.objectContaining({ skipOwnerPin: true })
      )
      expect(updateSessionState).toHaveBeenCalledTimes(1)

      // Mid-flight foreground connection switch must discard the untagged refresh.
      const deferred = Promise.withResolvers<unknown>()
      mocks.getLatestSessionMessages.mockReturnValueOnce(deferred.promise)
      const secondUpdate = vi.fn()
      const inflight = reconcileActiveTranscript({
        activeSessionIdRef: { current: 'rt-untagged' },
        busyRef: { current: false },
        requestSequenceRef: { current: 1 },
        resolveSession: resolveActiveTranscriptSession,
        selectedStoredSessionIdRef: { current: 'untagged-sess' },
        signatureRef: { current: new Map<string, string>() },
        updateSessionState: secondUpdate
      })

      await Promise.resolve()
      setConnection({
        baseUrl: 'https://other.example.test',
        connectionId: 'conn-2',
        mode: 'remote',
        profile: 'alpha'
      } as never)
      deferred.resolve({
        messages: [{ content: 'wrong-conn-msg', id: 2, role: 'assistant', timestamp: 2 }],
        session_id: 'untagged-sess'
      })
      await inflight

      expect(secondUpdate).not.toHaveBeenCalled()
    })

    it('passes skipOwnerPin on passive tile refreshes when resolution is none', async () => {
      $activeSessionId.set('rt-main')
      $sessions.set([])
      setSessionOwnerHint('unlisted-tile', { connectionId: 'gw-foreign', profile: 'beta' })
      publishSessionState('rt-tile-none', createClientSessionState('unlisted-tile'))
      $sessionTiles.set([{ runtimeId: 'rt-tile-none', storedSessionId: 'unlisted-tile' } as never])

      mocks.getLatestSessionMessages.mockResolvedValueOnce({
        messages: [{ content: 'tile-msg', id: 1, role: 'assistant', timestamp: 1 }],
        session_id: 'unlisted-tile'
      })

      const updateSessionState = vi.fn((_id, updater) => updater(createClientSessionState('unlisted-tile')))
      await reconcileTileTranscripts({
        requestSequenceRef: { current: 0 },
        signatureRef: { current: new Map<string, string>() },
        tiles: [{ runtimeId: 'rt-tile-none', storedSessionId: 'unlisted-tile' }],
        updateSessionState
      })

      expect(mocks.getLatestSessionMessages).toHaveBeenCalledWith(
        'unlisted-tile',
        undefined,
        expect.objectContaining({ passive: true, skipOwnerPin: true })
      )
    })
  })

  describe('6. Voice immediate revocation, TTS owner pinning & row-over-hint precedence', () => {
    it('stops microphone tracks immediately on VoiceLiveSession.close({ immediate: true })', () => {
      const stopTrack = vi.fn()
      const send = vi.fn()
      const onClosed = vi.fn()
      const session = new VoiceLiveSession(
        {
          onClosed,
          onDelegation: vi.fn(),
          onError: vi.fn(),
          onSpeakingChange: vi.fn()
        },
        { connectionId: 'conn-1', profile: 'alpha' }
      )

      ;(session as unknown as Record<string, unknown>).microphone = {
        getTracks: () => [{ stop: stopTrack }]
      }
      ;(session as unknown as Record<string, unknown>).events = {
        close: vi.fn(),
        readyState: 'open',
        send
      }

      session.close({ immediate: true })

      expect(stopTrack).toHaveBeenCalledTimes(1)
      expect(onClosed).toHaveBeenCalledWith('close_requested', null)
    })

    it('pins the entry owner across playSpeechText async fallback even if ambient scope switches mid-flight', async () => {
      const configDeferred = Promise.withResolvers<unknown>()
      const speakCalls: Array<Record<string, unknown>> = []

      mocks.hermesApi.mockImplementation((req: Record<string, unknown>) => {
        if (req.path === '/api/audio/voice-config') {
          return configDeferred.promise
        }

        if (req.path === '/api/audio/speak') {
          speakCalls.push(req)

          return Promise.resolve({ data_url: 'data:audio/mpeg;base64,AA==' })
        }

        return Promise.resolve({ ok: true })
      })

      class FakeAudio {
        private listeners = new Map<string, () => void>()
        addEventListener(event: string, fn: () => void) {
          this.listeners.set(event, fn)
        }
        removeEventListener(event: string) {
          this.listeners.delete(event)
        }
        play() {
          queueMicrotask(() => {
            this.listeners.get('playing')?.()
            this.listeners.get('ended')?.()
          })

          return Promise.resolve()
        }
        pause() {}
        load() {}
        src = ''
      }

      globalThis.Audio = FakeAudio as unknown as typeof Audio
      window.hermesDesktop = undefined as never

      setApiRequestConnection('gw-initial')
      setApiRequestProfile('alpha')

      const playback = playSpeechText('Hello pinned world', { source: 'read-aloud' })
      await Promise.resolve()

      // Switch ambient gateway/profile BEFORE voice-config resolves.
      setApiRequestConnection('gw-switched')
      setApiRequestProfile('beta')
      configDeferred.resolve({ ok: false })

      await playback

      expect(speakCalls).toHaveLength(1)
      expect(speakCalls[0]).toMatchObject({
        connectionId: 'gw-initial',
        path: '/api/audio/speak',
        profile: 'alpha'
      })
    })

    it('lets a unique current same-connection row beat a stale persisted foreground hint in ChatRuntimeBoundary', () => {
      setConnection({ connectionId: 'local', mode: 'local' } as never)
      $primaryGatewayRoute.set({ connectionId: 'local', mode: 'local' })
      $activeGatewayProfile.set('alpha')
      $activeProfile.set('alpha')
      setSessionOwnerHint('row-wins', { connectionId: 'local', profile: 'alpha' })
      setSessions([makeSessionInfo({ id: 'row-wins', profile: 'beta' })])

      const view = {
        ...PRIMARY_SESSION_VIEW,
        $messages,
        $runtimeId: atom<string | null>('rt-row-wins'),
        $storedId: atom<string | null>('row-wins')
      }

      render(
        <SessionViewProvider value={view}>
          <ChatRuntimeBoundary
            busy={false}
            onCancel={vi.fn()}
            onEdit={vi.fn()}
            onReload={vi.fn()}
            onThreadMessagesChange={vi.fn()}
            suppressMessages
          >
            <ScopeProbe />
          </ChatRuntimeBoundary>
        </SessionViewProvider>
      )

      const probe = screen.getByTestId('scope-probe')
      expect(probe.dataset.profile).toBe('beta')
      expect(probe.dataset.connection).toBe('local')
      expect(probe.dataset.unresolved).toBe('false')
    })
  })
})
