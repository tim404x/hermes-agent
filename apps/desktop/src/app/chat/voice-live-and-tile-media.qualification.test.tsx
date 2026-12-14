// @vitest-environment jsdom
import { act, renderHook } from '@testing-library/react'
import { atom } from 'nanostores'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import {
  setApiRequestConnection,
  setApiRequestProfile,
  type ResolvedOwner
} from '@/api/client'
import type { ComposerScope } from '@/app/chat/composer/scope'
import { useSessionTileActions } from '@/app/chat/session-tile-actions'
import { createClientSessionState } from '@/lib/chat-runtime'
import { VoiceLiveSession } from '@/lib/voice-live'
import {
  type ComposerAttachment,
  createComposerAttachmentOccurrenceId,
  createComposerAttachmentScope
} from '@/store/composer'
import { $activeGatewayProfile } from '@/store/profile'
import { $connection, $sessions } from '@/store/session'
import {
  $sessionStates,
  type SessionTileDelegate,
  setSessionTileDelegate
} from '@/store/session-states'

const mocks = vi.hoisted(() => ({
  hermesApi: vi.fn(),
  hermesApiAs: vi.fn()
}))

vi.mock('@/api/client', async importOriginal => {
  const actual = await importOriginal<typeof import('@/api/client')>()
  return {
    ...actual,
    hermesApi: (...args: unknown[]) => mocks.hermesApi(...args),
    hermesApiAs: (...args: unknown[]) => mocks.hermesApiAs(...args)
  }
})

vi.mock('@/i18n', () => ({
  useI18n: () => ({
    t: {
      desktop: {
        promptFailed: 'prompt failed',
        stopFailed: 'stop failed'
      }
    }
  })
}))

vi.mock('@/hermes', () => ({
  HermesGateway: class {},
  PROMPT_SUBMIT_REQUEST_TIMEOUT_MS: 1_000,
  setApiRequestProfile: vi.fn(),
  transcribeAudio: vi.fn()
}))

vi.mock('@/store/composer-queue', async importOriginal => {
  const actual = await importOriginal<typeof import('@/store/composer-queue')>()
  return {
    ...actual,
    serverOwnsComposerQueue: () => true
  }
})

class FakeEventTarget {
  private listeners = new Map<string, Array<(ev: unknown) => void>>()
  addEventListener(type: string, fn: (ev: unknown) => void) {
    const arr = this.listeners.get(type) ?? []
    arr.push(fn)
    this.listeners.set(type, arr)
  }
  removeEventListener(type: string, fn: (ev: unknown) => void) {
    const arr = this.listeners.get(type) ?? []
    this.listeners.set(type, arr.filter(x => x !== fn))
  }
  dispatch(type: string, ev: unknown = {}) {
    for (const fn of [...(this.listeners.get(type) ?? [])]) fn(ev)
  }
}

class FakeDataChannel extends FakeEventTarget {
  readyState: 'connecting' | 'open' | 'closed' = 'connecting'
  sent: string[] = []
  send = vi.fn((payload: string) => {
    this.sent.push(payload)
  })
  close = vi.fn(() => {
    this.readyState = 'closed'
  })
}

class FakePeerConnection extends FakeEventTarget {
  connectionState = 'new'
  iceGatheringState = 'complete'
  localDescription: { sdp: string; type: string } | null = null
  channel = new FakeDataChannel()
  setRemoteDescription = vi.fn(async () => undefined)
  createOffer = vi.fn(async () => ({ sdp: 'v=0-offer', type: 'offer' }))
  setLocalDescription = vi.fn(async (desc: { sdp: string; type: string }) => {
    this.localDescription = desc
  })
  addTrack = vi.fn()
  createDataChannel = vi.fn(() => this.channel)
  close = vi.fn(() => {
    this.connectionState = 'closed'
    this.dispatch('connectionstatechange')
  })
}

describe('757a4cc5 exact-tree behavioral qualification contracts', () => {
  let lastPeer: FakePeerConnection
  let origRTC: unknown
  let origMediaDevices: unknown
  let origAudio: unknown

  beforeEach(() => {
    vi.clearAllMocks()
    setApiRequestConnection(null)
    setApiRequestProfile(null)
    $connection.set(null)
    $sessions.set([])
    $sessionStates.set({})
    $activeGatewayProfile.set('default')

    origRTC = globalThis.RTCPeerConnection
    origMediaDevices = navigator.mediaDevices
    origAudio = globalThis.Audio

    globalThis.RTCPeerConnection = class extends FakePeerConnection {
      constructor() {
        super()
        lastPeer = this
      }
    } as unknown as typeof RTCPeerConnection

    globalThis.Audio = class {
      autoplay = false
      muted = false
      srcObject: unknown = null
      play = vi.fn(async () => undefined)
      pause = vi.fn()
    } as unknown as typeof Audio
  })

  afterEach(() => {
    globalThis.RTCPeerConnection = origRTC as typeof RTCPeerConnection
    Object.defineProperty(navigator, 'mediaDevices', { configurable: true, value: origMediaDevices })
    globalThis.Audio = origAudio as typeof Audio
  })

  it('snapshots start()-entry ambient owner for BOTH create and Nous release across mid-setup gateway/profile switch', async () => {
    const stopTrack = vi.fn()
    const micDeferred = Promise.withResolvers<MediaStream>()
    Object.defineProperty(navigator, 'mediaDevices', {
      configurable: true,
      value: { getUserMedia: vi.fn(() => micDeferred.promise) }
    })

    const calls: Array<{ owner: ResolvedOwner; path: string; body?: unknown }> = []
    mocks.hermesApiAs.mockImplementation(async (owner: ResolvedOwner, req: { path: string; body?: unknown }) => {
      calls.push({ owner, path: req.path, body: req.body })
      if (req.path === '/api/audio/voice-live/session') {
        return { ok: true, release_id: 'olg_pin_1', transport: { sdp: 'v=0-answer' } }
      }
      return { ok: true }
    })

    setApiRequestConnection('gw-original')
    setApiRequestProfile('alpha')

    const onClosed = vi.fn()
    const session = new VoiceLiveSession(
      { onClosed, onDelegation: vi.fn(), onError: vi.fn(), onSpeakingChange: vi.fn() },
      null
    )

    const startPromise = session.start([])
    await Promise.resolve()

    // Switch ambient gateway & profile BEFORE getUserMedia resolves.
    setApiRequestConnection('gw-foreign')
    setApiRequestProfile('beta')

    micDeferred.resolve({
      getAudioTracks: () => [{ enabled: true, stop: stopTrack }],
      getTracks: () => [{ enabled: true, stop: stopTrack }]
    } as unknown as MediaStream)

    await startPromise
    lastPeer.channel.readyState = 'open'
    session.close({ immediate: true })

    expect(calls.map(c => ({ owner: c.owner, path: c.path }))).toEqual([
      { owner: { connectionId: 'gw-original', profile: 'alpha' }, path: '/api/audio/voice-live/session' },
      { owner: { connectionId: 'gw-original', profile: 'alpha' }, path: '/api/audio/voice-live/release' }
    ])
    expect(stopTrack).toHaveBeenCalledTimes(1)
    expect(onClosed).toHaveBeenCalledTimes(1)
  })

  it('preserves explicit legacy connectionless primary { connectionId: null, profile } on both create and release', async () => {
    const stopTrack = vi.fn()
    Object.defineProperty(navigator, 'mediaDevices', {
      configurable: true,
      value: {
        getUserMedia: vi.fn(async () => ({
          getAudioTracks: () => [{ enabled: true, stop: stopTrack }],
          getTracks: () => [{ enabled: true, stop: stopTrack }]
        }))
      }
    })

    const calls: Array<{ owner: ResolvedOwner; path: string }> = []
    mocks.hermesApiAs.mockImplementation(async (owner: ResolvedOwner, req: { path: string }) => {
      calls.push({ owner, path: req.path })
      if (req.path === '/api/audio/voice-live/session') {
        return { ok: true, release_id: 'olg_legacy', transport: { sdp: 'v=0-answer' } }
      }
      return { ok: true }
    })

    setApiRequestConnection('gw-foreign')
    setApiRequestProfile('beta')

    const session = new VoiceLiveSession(
      { onClosed: vi.fn(), onDelegation: vi.fn(), onError: vi.fn(), onSpeakingChange: vi.fn() },
      { connectionId: null, profile: 'legacy-primary' }
    )

    await session.start([])
    session.close({ immediate: true })

    expect(calls).toEqual([
      { owner: { connectionId: null, profile: 'legacy-primary' }, path: '/api/audio/voice-live/session' },
      { owner: { connectionId: null, profile: 'legacy-primary' }, path: '/api/audio/voice-live/release' }
    ])
    expect(stopTrack).toHaveBeenCalledTimes(1)
  })

  it('releases ONCE on original owner, stops mic ONCE, and skips setRemoteDescription when owner revokes during in-flight POST', async () => {
    const stopTrack = vi.fn()
    Object.defineProperty(navigator, 'mediaDevices', {
      configurable: true,
      value: {
        getUserMedia: vi.fn(async () => ({
          getAudioTracks: () => [{ enabled: true, stop: stopTrack }],
          getTracks: () => [{ enabled: true, stop: stopTrack }]
        }))
      }
    })

    const postDeferred = Promise.withResolvers<unknown>()
    const calls: Array<{ owner: ResolvedOwner; path: string }> = []
    mocks.hermesApiAs.mockImplementation((owner: ResolvedOwner, req: { path: string }) => {
      calls.push({ owner, path: req.path })
      if (req.path === '/api/audio/voice-live/session') return postDeferred.promise
      return Promise.resolve({ ok: true })
    })

    let confirmed = true
    const onClosed = vi.fn()
    const session = new VoiceLiveSession(
      { onClosed, onDelegation: vi.fn(), onError: vi.fn(), onSpeakingChange: vi.fn() },
      { connectionId: 'gw-a', profile: 'alpha' }
    )

    const startPromise = session.start([], { isOwnerConfirmed: () => confirmed })
    await vi.waitFor(() => expect(calls).toHaveLength(1))

    // Owner revoked AND ambient scope switched while session POST is in flight.
    confirmed = false
    setApiRequestConnection('gw-b')
    setApiRequestProfile('beta')

    postDeferred.resolve({ ok: true, release_id: 'olg_abort_revoked', transport: { sdp: 'v=0-answer' } })
    await startPromise

    expect(calls).toEqual([
      { owner: { connectionId: 'gw-a', profile: 'alpha' }, path: '/api/audio/voice-live/session' },
      { owner: { connectionId: 'gw-a', profile: 'alpha' }, path: '/api/audio/voice-live/release' }
    ])
    expect(lastPeer.setRemoteDescription).not.toHaveBeenCalled()
    expect(stopTrack).toHaveBeenCalledTimes(1)
    expect(onClosed).toHaveBeenCalledTimes(1)
  })

  it('releases ONCE and stops mic ONCE when graceful close() escalates to close({ immediate: true })', async () => {
    const stopTrack = vi.fn()
    Object.defineProperty(navigator, 'mediaDevices', {
      configurable: true,
      value: {
        getUserMedia: vi.fn(async () => ({
          getAudioTracks: () => [{ enabled: true, stop: stopTrack }],
          getTracks: () => [{ enabled: true, stop: stopTrack }]
        }))
      }
    })

    const releaseCalls: ResolvedOwner[] = []
    mocks.hermesApiAs.mockImplementation(async (owner: ResolvedOwner, req: { path: string }) => {
      if (req.path === '/api/audio/voice-live/session') {
        return { ok: true, release_id: 'olg_escalate', transport: { sdp: 'v=0-answer' } }
      }
      if (req.path === '/api/audio/voice-live/release') {
        releaseCalls.push(owner)
      }
      return { ok: true }
    })

    const onClosed = vi.fn()
    const session = new VoiceLiveSession(
      { onClosed, onDelegation: vi.fn(), onError: vi.fn(), onSpeakingChange: vi.fn() },
      { connectionId: 'gw-a', profile: 'alpha' }
    )

    await session.start([])
    lastPeer.channel.readyState = 'open'

    session.close()
    expect(onClosed).not.toHaveBeenCalled()
    session.close({ immediate: true })

    expect(releaseCalls).toEqual([{ connectionId: 'gw-a', profile: 'alpha' }])
    expect(stopTrack).toHaveBeenCalledTimes(1)
    expect(onClosed).toHaveBeenCalledTimes(1)
  })

  it('pins connectionless-primary tile audio clip HTTP upload to the tile profile and refuses foreign named gateway', async () => {
    const STORED_ID = 'stored-legacy-tile'
    const RUNTIME_ID = 'runtime-legacy-tile'
    const AUDIO_PATH = '/tmp/voice-note.m4a'

    const tileState = createClientSessionState(STORED_ID)
    tileState.owner = 'legacy-prof'
    $sessionStates.set({ [RUNTIME_ID]: tileState })

    const delegate: SessionTileDelegate = {
      archiveSession: vi.fn(async () => undefined),
      branchSession: vi.fn(async () => undefined),
      branchSessionAtMessage: vi.fn(async () => true),
      deleteSession: vi.fn(async () => undefined),
      executeSlash: vi.fn(async () => undefined),
      interruptSession: vi.fn(async () => undefined),
      resumeTile: vi.fn(async () => RUNTIME_ID),
      submitToSession: vi.fn(async () => ({
        runtimeSessionId: RUNTIME_ID,
        storedSessionId: null
      })),
      updateSession: vi.fn((_id, updater) => updater($sessionStates.get()[RUNTIME_ID] ?? tileState))
    }
    setSessionTileDelegate(delegate)

    ;(window as unknown as Record<string, unknown>).hermesDesktop = {
      getStagedMediaMime: vi.fn(() => undefined),
      readFileDataUrl: vi.fn(async () => 'data:audio/mp4;base64,AAAA')
    }

    const scope: ComposerScope = {
      $awaitingInput: atom(false),
      $messages: atom([]),
      attachments: createComposerAttachmentScope(),
      connectionId: null,
      profile: 'legacy-prof',
      target: `tile:${STORED_ID}`
    }

    const attachment: ComposerAttachment = {
      detail: AUDIO_PATH,
      id: `audio:${AUDIO_PATH}`,
      kind: 'audio',
      label: 'voice-note.m4a',
      occurrenceId: createComposerAttachmentOccurrenceId(),
      path: AUDIO_PATH
    }

    mocks.hermesApi.mockResolvedValue({ mime_type: 'audio/mp4', path: '/srv/uploads/voice-note.m4a' })

    const requestGateway = vi.fn(async (method: string, params?: Record<string, unknown>) =>
      method === 'prompt.submit' ? { admission_id: params?.submission_id, status: 'started' } : {}
    ) as unknown as <T>(
      method: string,
      params?: Record<string, unknown>,
      timeoutMs?: number,
      signal?: AbortSignal
    ) => Promise<T>

    // Case 1: Unnamed remote primary active, but foreground profile switched to 'other'.
    $connection.set({
      baseUrl: 'https://remote-primary.example',
      mode: 'remote',
      profile: 'other',
      token: 'tok',
      wsUrl: 'wss://remote-primary.example/ws'
    } as never)
    $activeGatewayProfile.set('other')

    scope.attachments.add(attachment)

    const { result } = renderHook(() =>
      useSessionTileActions({
        requestGateway,
        runtimeId: RUNTIME_ID,
        scope,
        storedSessionId: STORED_ID
      })
    )

    await act(async () => {
      await result.current.submitText('listen to this clip')
    })

    expect(mocks.hermesApi).toHaveBeenCalledTimes(1)
    expect(mocks.hermesApi).toHaveBeenCalledWith(
      expect.objectContaining({
        connectionId: undefined,
        method: 'POST',
        path: '/api/chat/media-upload',
        profile: 'legacy-prof'
      })
    )

    // Case 2: Foreground switched to a foreign named gateway 'gw-B' -> must refuse, never upload to gw-B!
    mocks.hermesApi.mockClear()
    $connection.set({
      baseUrl: 'https://gw-b.example',
      connectionId: 'gw-B',
      mode: 'remote',
      profile: 'other',
      token: 'tok-b',
      wsUrl: 'wss://gw-b.example/ws'
    } as never)

    scope.attachments.add({
      ...attachment,
      attachedSessionId: undefined,
      occurrenceId: createComposerAttachmentOccurrenceId()
    })

    let okSecond = true
    await act(async () => {
      okSecond = await result.current.submitText('must not leak to gw-B')
    })

    expect(okSecond).toBe(false)
    expect(mocks.hermesApi).not.toHaveBeenCalled()
  })
})
