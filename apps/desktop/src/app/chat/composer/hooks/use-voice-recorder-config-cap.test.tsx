import { act, cleanup, renderHook } from '@testing-library/react'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import { setApiRequestConnection, setApiRequestProfile } from '@/api/client'
import { syncSttLease } from '@/lib/stt-lease'
import { fetchVoiceClientConfigFor } from '@/lib/voice-client-direct'
import { openDictationStream } from '@/lib/voice-stream'

import type { MicRecorderOptions, MicRecording } from './use-mic-recorder'
import { useVoiceRecorder } from './use-voice-recorder'

// #154537: tiles must honour their own config, including Bot tiles that stay
// visible while the foreground profile (or connection) changes.
let recording = false
let micOptions: MicRecorderOptions | undefined
let scope: { connectionId?: null | string; ownerUnresolved?: boolean; profile?: null | string } = {}
let gateway = 0
const api = vi.fn()

const micHandle = {
  cancel: vi.fn(() => {
    recording = false
  }),
  start: vi.fn(async (options: MicRecorderOptions) => {
    micOptions = options
    recording = true
  }),
  stop: vi.fn<() => Promise<MicRecording | null>>(async () => {
    recording = false

    return null
  })
}

vi.mock('./use-mic-recorder', () => ({
  useMicRecorder: () => ({
    handle: micHandle,
    levelStore: { get: () => 0, listen: () => () => {}, subscribe: () => () => {} },
    get recording() {
      return recording
    }
  })
}))

vi.mock('@/lib/stt-lease', () => ({
  syncSttLease: vi.fn(async () => undefined),
  VOICE_INPUT_LEASE: 'desktop:voice-input:test'
}))

vi.mock('@/lib/voice-client-direct', () => ({ fetchVoiceClientConfigFor: vi.fn().mockResolvedValue(null) }))
vi.mock('@/lib/voice-stream', () => ({ openDictationStream: vi.fn().mockResolvedValue(null) }))
vi.mock('@/store/notifications', () => ({ notify: vi.fn(), notifyError: vi.fn() }))

vi.mock(import('@/store/desktop-metrics'), async importOriginal => ({
  ...(await importOriginal()),
  recordFeatureUse: vi.fn()
}))

vi.mock('@/i18n', () => ({
  useI18n: () => ({ t: { notifications: { voice: {} } } })
}))

vi.mock('../scope', () => ({ useComposerScope: () => scope }))

const voiceConfig = (seconds: unknown) => ({ voice: { max_recording_seconds: seconds } })

describe('dictation cap from voice.max_recording_seconds', () => {
  beforeEach(() => {
    vi.useFakeTimers()
    recording = false
    micOptions = undefined
    scope = {}
    // A fresh owner per test: the last known cap is remembered per owner.
    gateway += 1
    setApiRequestConnection(`gateway-${gateway}`)
    setApiRequestProfile('default')
    micHandle.cancel.mockClear()
    micHandle.start.mockClear()
    micHandle.stop.mockClear()
    vi.mocked(syncSttLease).mockClear()
    vi.mocked(fetchVoiceClientConfigFor).mockReset().mockResolvedValue(null)
    vi.mocked(openDictationStream).mockReset().mockResolvedValue(null)
    api.mockReset()
    Object.defineProperty(window, 'hermesDesktop', { configurable: true, value: { api } })
  })

  afterEach(() => {
    cleanup()
    setApiRequestConnection(null)
    setApiRequestProfile(null)
    Reflect.deleteProperty(window, 'hermesDesktop')
    vi.useRealTimers()
  })

  function mountRecorder() {
    return renderHook(() =>
      useVoiceRecorder({
        focusInput: () => undefined,
        onTranscribeAudio: async () => '',
        onTranscript: () => undefined
      })
    )
  }

  async function dictate(recorder: ReturnType<typeof mountRecorder>) {
    await act(async () => {
      recorder.result.current.dictate()
    })
  }

  async function startRecorder() {
    const recorder = mountRecorder()

    await dictate(recorder)
    expect(micHandle.start).toHaveBeenCalledTimes(1)

    return recorder
  }

  async function advance(ms: number) {
    await act(async () => {
      await vi.advanceTimersByTimeAsync(ms)
    })
  }

  // The cap is checked on the recorder's 250 ms tick.
  async function expectCap(seconds: number) {
    await advance(seconds * 1000 - 1)
    expect(micHandle.stop).not.toHaveBeenCalled()
    await advance(250)
    expect(micHandle.stop).toHaveBeenCalledTimes(1)
  }

  // One finished take from this owner, so its cap is known.
  async function finishTake(seconds: number) {
    api.mockResolvedValue(voiceConfig(seconds))
    const recorder = await startRecorder()

    await dictate(recorder)
    expect(micHandle.stop).toHaveBeenCalledTimes(1)
    micHandle.start.mockClear()
    micHandle.stop.mockClear()

    return recorder
  }

  it('a composer without an explicit owner uses the ambient owner at mic-open', async () => {
    api.mockResolvedValue(voiceConfig(600))
    await startRecorder()
    await expectCap(600)
    expect(api).toHaveBeenCalledWith(
      expect.objectContaining({ connectionId: `gateway-${gateway}`, path: '/api/config', profile: 'default' })
    )
  })

  it.each([
    { foreground: 600, owner: 120 },
    { foreground: 120, owner: 600 }
  ])('uses the tile owner cap ($owner), not the foreground cap ($foreground)', async ({ foreground, owner }) => {
    const tileProfile = `bot-owner-${gateway}`
    scope = { connectionId: 'bot-gateway', profile: tileProfile }
    api.mockImplementation(async (request: { connectionId?: string; profile?: string }) =>
      voiceConfig(request.connectionId === 'bot-gateway' && request.profile === tileProfile ? owner : foreground)
    )
    const recorder = await startRecorder()

    // Foreground switches and same-owner tile scope rerenders keep this take bound to its opening owner and cap.
    setApiRequestConnection('gateway-b')
    setApiRequestProfile('other-profile')
    scope = { connectionId: 'bot-gateway', profile: tileProfile }
    recorder.rerender()
    expect(micHandle.cancel).not.toHaveBeenCalled()
    await expectCap(owner)
    expect(api).toHaveBeenCalledWith(
      expect.objectContaining({ connectionId: 'bot-gateway', path: '/api/config', profile: tileProfile })
    )
  })

  it('cancels immediately on an explicit scope owner switch without retargeting, transcribing, or reviving on A->B->A', async () => {
    const capA = Promise.withResolvers<Record<string, unknown>>()
    const onTranscribeAudio = vi.fn(async () => 'should-not-transcribe')
    const onTranscript = vi.fn()
    const ownerA = { connectionId: 'bot-gateway', profile: `bot-owner-a-${gateway}` }
    const ownerB = { connectionId: 'gateway-b', profile: `other-profile-${gateway}` }

    scope = { ...ownerA }
    api.mockImplementation((request: { profile?: string }) =>
      request.profile === ownerA.profile ? capA.promise : Promise.resolve(voiceConfig(600))
    )

    const recorder = renderHook(() =>
      useVoiceRecorder({
        focusInput: () => undefined,
        onTranscribeAudio,
        onTranscript
      })
    )

    await dictate(recorder)
    expect(micHandle.start).toHaveBeenCalledTimes(1)
    expect(recorder.result.current.voiceStatus).toBe('recording')

    // Genuine same-composer ownership switch A -> B cancels immediately and releases only Owner A's lease once.
    scope = { ...ownerB }
    recorder.rerender()
    expect(micHandle.cancel).toHaveBeenCalledTimes(1)
    expect(recorder.result.current.voiceStatus).toBe('idle')
    expect(syncSttLease).toHaveBeenCalledWith('desktop:voice-input:test', false, ownerA)

    // Flickering back B -> A must not revive the revoked take; late Owner A cap (2s) must not fire stop().
    scope = { ...ownerA }
    recorder.rerender()
    await act(async () => {
      capA.resolve(voiceConfig(2))
    })
    await advance(10_000)
    expect(micHandle.stop).not.toHaveBeenCalled()
    expect(onTranscribeAudio).not.toHaveBeenCalled()
    expect(onTranscript).not.toHaveBeenCalled()

    // Starting a fresh take on Owner B honours Owner B's own cap (600s).
    scope = { ...ownerB }
    recorder.rerender()
    await dictate(recorder)
    expect(micHandle.start).toHaveBeenCalledTimes(2)
    await expectCap(600)
    expect(api).toHaveBeenCalledWith(
      expect.objectContaining({ connectionId: ownerB.connectionId, path: '/api/config', profile: ownerB.profile })
    )
  })

  it('keeps an unscoped dictation alive across same-owner scope narrowing and cancels on conflicting narrowing', async () => {
    const resolvedConn = `gateway-${gateway}`
    api.mockResolvedValue(voiceConfig(300))
    const recorder = await startRecorder()

    // Fresh-draft -> created-session handoff / late list hydration naming the same opening owner keeps the take.
    scope = { connectionId: resolvedConn, profile: 'default' }
    recorder.rerender()
    expect(micHandle.cancel).not.toHaveBeenCalled()
    expect(recorder.result.current.voiceStatus).toBe('recording')
    await expectCap(300)

    // Conflicting narrowing (undefined -> different owner) cancels immediately.
    micHandle.start.mockClear()
    micHandle.stop.mockClear()
    micHandle.cancel.mockClear()
    scope = {}
    recorder.rerender()
    await dictate(recorder)
    expect(micHandle.start).toHaveBeenCalledTimes(1)

    scope = { connectionId: resolvedConn, profile: 'different-profile' }
    recorder.rerender()
    expect(micHandle.cancel).toHaveBeenCalledTimes(1)
    expect(recorder.result.current.voiceStatus).toBe('idle')
    await advance(301_000)
    expect(micHandle.stop).not.toHaveBeenCalled()
  })

  it('cancels immediately when owner becomes unresolved and ignores delayed config cap', async () => {
    const capPending = Promise.withResolvers<Record<string, unknown>>()
    const ownerA = { connectionId: 'bot-gateway', profile: `bot-unresolved-${gateway}` }
    scope = { ...ownerA }
    api.mockReturnValue(capPending.promise)

    const recorder = await startRecorder()

    scope = { ownerUnresolved: true }
    recorder.rerender()
    expect(micHandle.cancel).toHaveBeenCalledTimes(1)
    expect(recorder.result.current.voiceStatus).toBe('idle')
    expect(syncSttLease).toHaveBeenLastCalledWith('desktop:voice-input:test', false, ownerA)

    await act(async () => {
      capPending.resolve(voiceConfig(1))
    })
    await advance(5_000)
    expect(micHandle.stop).not.toHaveBeenCalled()
  })

  it('never falls back to blob transcription or delivers text when ownership is lost during live stream stop', async () => {
    const streamStop = Promise.withResolvers<string>()
    const streamSession = {
      cancel: vi.fn(),
      pushAudio: vi.fn(),
      stop: vi.fn(() => streamStop.promise)
    }
    vi.mocked(fetchVoiceClientConfigFor).mockResolvedValue({ stt: { streaming: true } } as never)
    vi.mocked(openDictationStream).mockResolvedValue(streamSession)

    const onTranscribeAudio = vi.fn(async () => 'fallback-blob-transcript')
    const onTranscript = vi.fn()
    const onTranscriptAndSend = vi.fn()
    const ownerA = { connectionId: 'bot-gateway', profile: `bot-live-${gateway}` }
    scope = { ...ownerA }
    api.mockResolvedValue(voiceConfig(120))
    micHandle.stop.mockImplementationOnce(async () => {
      recording = false

      return { audio: new Blob(['pcm'], { type: 'audio/webm' }), durationMs: 1000, heardSpeech: true }
    })

    const recorder = renderHook(() =>
      useVoiceRecorder({
        focusInput: () => undefined,
        onTranscribeAudio,
        onTranscript,
        onTranscriptAndSend
      })
    )

    await dictate(recorder)
    await act(async () => {
      micOptions?.onPcmRate?.(16000)
      await Promise.resolve()
      await Promise.resolve()
    })
    expect(openDictationStream).toHaveBeenCalledTimes(1)

    // Stop dictation; live stream stop() is still awaiting server finalization.
    let stopPromise!: Promise<void>
    await act(async () => {
      recorder.result.current.stopAndSend()
      stopPromise = Promise.resolve()
      await stopPromise
    })
    expect(streamSession.stop).toHaveBeenCalledTimes(1)

    // Ownership changes mid-liveTranscript; live stream resolves empty (null fallback candidate).
    scope = { connectionId: 'gateway-b', profile: 'owner-b' }
    recorder.rerender()

    await act(async () => {
      streamStop.resolve('')
      await Promise.resolve()
      await Promise.resolve()
    })

    expect(streamSession.cancel).toHaveBeenCalled()
    expect(onTranscribeAudio).not.toHaveBeenCalled()
    expect(onTranscript).not.toHaveBeenCalled()
    expect(onTranscriptAndSend).not.toHaveBeenCalled()
    expect(recorder.result.current.voiceStatus).toBe('idle')
  })

  it('stops forwarding PCM and cancels live stream when owner is lost before commit', async () => {
    const streamSession = {
      cancel: vi.fn(),
      pushAudio: vi.fn(),
      stop: vi.fn(async () => 'text')
    }
    vi.mocked(fetchVoiceClientConfigFor).mockResolvedValue({ stt: { streaming: true } } as never)
    vi.mocked(openDictationStream).mockResolvedValue(streamSession)

    scope = { connectionId: 'bot-gateway', profile: `bot-pcm-${gateway}` }
    api.mockResolvedValue(voiceConfig(120))

    const recorder = await startRecorder()

    await act(async () => {
      micOptions?.onPcmRate?.(16000)
      await Promise.resolve()
      await Promise.resolve()
    })
    expect(openDictationStream).toHaveBeenCalledTimes(1)

    const chunk1 = new ArrayBuffer(8)
    micOptions?.onPcm?.(chunk1)
    expect(streamSession.pushAudio).toHaveBeenCalledTimes(1)

    scope = { ownerUnresolved: true }
    recorder.rerender()

    const chunk2 = new ArrayBuffer(8)
    micOptions?.onPcm?.(chunk2)
    expect(streamSession.pushAudio).toHaveBeenCalledTimes(1)
    expect(streamSession.cancel).toHaveBeenCalled()
  })

  it('a stale handle.start settling after cancel and replacement take does not clobber the replacement take', async () => {
    const startA = Promise.withResolvers<void>()
    const ownerA = { connectionId: 'bot-gateway', profile: `bot-stale-a-${gateway}` }
    const ownerB = { connectionId: 'bot-gateway', profile: `bot-stale-b-${gateway}` }
    scope = { ...ownerA }
    api.mockResolvedValue(voiceConfig(120))

    micHandle.start.mockImplementationOnce(async (options: MicRecorderOptions) => {
      micOptions = options
      await startA.promise
      recording = true
    })

    const recorder = mountRecorder()

    await act(async () => {
      recorder.result.current.dictate()
    })
    expect(micHandle.start).toHaveBeenCalledTimes(1)

    // Switch to Owner B (cancels A while startA is pending) and immediately start a replacement take on B.
    scope = { ...ownerB }
    recorder.rerender()
    expect(micHandle.cancel).toHaveBeenCalledTimes(1)

    micHandle.cancel.mockClear()
    await dictate(recorder)
    expect(micHandle.start).toHaveBeenCalledTimes(2)
    expect(recorder.result.current.voiceStatus).toBe('recording')

    // Now the stale startA settles: must NOT cancel B's mic or clear B's active take or release B's lease.
    await act(async () => {
      startA.resolve()
      await Promise.resolve()
    })

    expect(micHandle.cancel).not.toHaveBeenCalled()
    expect(recorder.result.current.voiceStatus).toBe('recording')
    expect(syncSttLease).not.toHaveBeenCalledWith('desktop:voice-input:test', false, ownerB)
    await expectCap(120)
  })

  it('preserves explicit legacy primary connectionId: null across foreground switches and cancels if null disappears', async () => {
    const legacyProfile = `legacy-primary-${gateway}`
    scope = { connectionId: null, profile: legacyProfile }
    api.mockResolvedValue(voiceConfig(180))

    const recorder = await startRecorder()

    const req = api.mock.calls[0]![0] as Record<string, unknown>
    expect(req.path).toBe('/api/config')
    expect(req.profile).toBe(legacyProfile)
    expect('connectionId' in req).toBe(false)

    // Foreground gateway switch + same-owner rerender keeps explicit legacy primary alive.
    setApiRequestConnection('gw-foreign')
    setApiRequestProfile('foreign-profile')
    scope = { connectionId: null, profile: legacyProfile }
    recorder.rerender()
    expect(micHandle.cancel).not.toHaveBeenCalled()

    // Losing explicit `connectionId: null` (becoming undefined) revokes the take immediately.
    scope = { connectionId: undefined, profile: legacyProfile }
    recorder.rerender()
    expect(micHandle.cancel).toHaveBeenCalledTimes(1)
    expect(recorder.result.current.voiceStatus).toBe('idle')
    await advance(181_000)
    expect(micHandle.stop).not.toHaveBeenCalled()
  })

  it.each([
    { value: undefined, seconds: 120 },
    { value: false, seconds: 120 },
    { value: Number.NaN, seconds: 120 },
    { value: 900, seconds: 900 },
    { value: 1.9, seconds: 1 }
  ])('defaults or truncates an owner cap of $value to $seconds seconds', async ({ value, seconds }) => {
    api.mockResolvedValue(voiceConfig(value))
    await startRecorder()
    await expectCap(seconds)
  })

  it('a cap beyond the browser timer limit (30 days) does not stop the take early', async () => {
    api.mockResolvedValue(voiceConfig(30 * 24 * 3600))
    await startRecorder()
    await advance(3_600_000)
    expect(micHandle.stop).not.toHaveBeenCalled()
  })

  it('opens the mic without waiting for the owner config, then applies its cap', async () => {
    const config = Promise.withResolvers<Record<string, unknown>>()

    api.mockReturnValue(config.promise)
    await startRecorder()

    // The owner has not answered 30 s in: the take is already recording.
    await advance(30_000)
    await act(async () => {
      config.resolve(voiceConfig(600))
    })

    // The cap counts from mic-open, not from the late answer.
    await expectCap(570)
  })

  it('a late owner config does not restart a take that already stopped', async () => {
    const config = Promise.withResolvers<Record<string, unknown>>()

    api.mockReturnValue(config.promise)
    const recorder = await startRecorder()

    await dictate(recorder)
    expect(micHandle.stop).toHaveBeenCalledTimes(1)

    await act(async () => {
      config.resolve(voiceConfig(600))
    })
    await advance(601_000)
    expect(micHandle.stop).toHaveBeenCalledTimes(1)
  })

  it.each([0, -5])('an owner cap of %s means no cap: the take runs until the user stops it', async value => {
    api.mockResolvedValue(voiceConfig(value))
    await startRecorder()
    await advance(3_600_000)
    expect(micHandle.stop).not.toHaveBeenCalled()
  })

  it('uses the default when the owner config is unavailable and no cap is known', async () => {
    api.mockRejectedValue(new Error('offline'))
    await startRecorder()
    await expectCap(120)
  })

  it('a failed read keeps the owner\'s last known 900 s cap', async () => {
    const recorder = await finishTake(900)

    api.mockRejectedValue(new Error('offline'))
    await dictate(recorder)
    expect(micHandle.start).toHaveBeenCalledTimes(1)
    await expectCap(900)
  })

  it('a failed read keeps the owner\'s last known "no limit"', async () => {
    const recorder = await finishTake(0)

    api.mockRejectedValue(new Error('offline'))
    await dictate(recorder)
    expect(micHandle.start).toHaveBeenCalledTimes(1)
    await advance(3_600_000)
    expect(micHandle.stop).not.toHaveBeenCalled()
  })

  it('a mic error mid-take with no cap returns to idle, releases the lease and can start again', async () => {
    api.mockResolvedValue(voiceConfig(0))
    const recorder = await startRecorder()

    expect(recorder.result.current.voiceStatus).toBe('recording')

    // useMicRecorder tore the mic down itself (MediaRecorder onerror).
    await act(async () => {
      recording = false
      micOptions?.onError?.(new Error('device lost'))
    })
    expect(recorder.result.current.voiceStatus).toBe('idle')
    expect(syncSttLease).toHaveBeenLastCalledWith('desktop:voice-input:test', false, expect.anything())

    await dictate(recorder)
    expect(micHandle.start).toHaveBeenCalledTimes(2)
    expect(recorder.result.current.voiceStatus).toBe('recording')
  })
})
