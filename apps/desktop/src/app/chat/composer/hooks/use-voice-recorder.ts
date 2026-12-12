import { useCallback, useEffect, useLayoutEffect, useRef, useState } from 'react'

import { hermesApiAs } from '@/api/client'
import { type ResolvedOwner, resolveOwnerNow } from '@/hermes'
import { useI18n } from '@/i18n'
import { readOwnerSttGate } from '@/lib/stt-gate'
import { syncSttLease, VOICE_INPUT_LEASE } from '@/lib/stt-lease'
import { fetchVoiceClientConfigFor } from '@/lib/voice-client-direct'
import { type DictationStreamSession, openDictationStream } from '@/lib/voice-stream'
import { recordFeatureUse } from '@/store/desktop-metrics'
import { notify, notifyError } from '@/store/notifications'
import { knownVoiceMaxRecordingSeconds, rememberVoiceMaxRecordingSeconds } from '@/store/voice-prefs'

import { useComposerScope } from '../scope'
import type { VoiceActivityState, VoiceStatus } from '../types'

import { useMicRecorder } from './use-mic-recorder'

interface VoiceRecorderOptions {
  onDictationChange?: (active: boolean) => void
  onTranscribeAudio?: (audio: Blob, owner?: ResolvedOwner) => Promise<string>
  focusInput: () => void
  onTranscript: (text: string) => void
  /** Stop-and-send: the settled transcript goes straight out as the turn (empty text sends the
   *  draft the user already typed). */
  onTranscriptAndSend?: (text: string) => void
  /** Session owner for a surface outside every composer scope (a plugin's room bound to its own
   *  connection and profile); a composer leaves it unset and its scope supplies the owner. */
  owner?: { connectionId: null | string; profile: null | string }
}

interface ScopeOwner {
  connectionId?: null | string
  profile?: null | string
}

/**
 * One dictation, from mic-open to the settled transcript. Its owner is
 * resolved once at mic-open and used for the warm-up, the transcription and
 * the release, so a gateway/profile switch mid-recording cannot split them
 * across backends. `warmup` settles when that mic-open warm-up settled.
 */
interface Dictation {
  opening?: Promise<void>
  stopping?: Promise<void>
  /** Whether an STT warm-up lease was acquired for this take and has not yet been released. */
  leaseAcquired?: boolean
  /** Latched once ownership turns ambiguous or mismatches so A -> B -> A cannot revive this take. */
  revoked?: boolean
  owner: ResolvedOwner
  /** Explicit scope fields observed at or since mic-open; once observed explicitly (including
   *  `connectionId: null`), disappearing or changing them invalidates the take permanently. */
  scopeOwner: ScopeOwner
  warmup: Promise<void>
  /** Live STT session (stt.streaming): resolves to null when the host has no live wire. */
  live?: () => Promise<DictationStreamSession | null>
  /** False once audio captured before the live session opened overflowed its buffer: the live
   *  text misses those words, so the recorded clip is transcribed instead. */
  liveComplete?: () => boolean
}

function confirmDictationOwner(current: ScopeOwner, ownerUnresolved: boolean, dictation: Dictation): boolean {
  if (dictation.revoked || ownerUnresolved) {
    dictation.revoked = true

    return false
  }

  const connectionOk =
    dictation.scopeOwner.connectionId !== undefined
      ? current.connectionId === dictation.scopeOwner.connectionId
      : current.connectionId === undefined || current.connectionId === dictation.owner.connectionId

  const profileOk =
    dictation.scopeOwner.profile !== undefined
      ? current.profile === dictation.scopeOwner.profile
      : current.profile === undefined || current.profile === dictation.owner.profile

  if (!connectionOk || !profileOk) {
    dictation.revoked = true

    return false
  }

  // Latch any newly narrowed explicit scope field once both halves match the opening owner.
  if (dictation.scopeOwner.connectionId === undefined && current.connectionId !== undefined) {
    dictation.scopeOwner.connectionId = current.connectionId
  }

  if (dictation.scopeOwner.profile === undefined && current.profile !== undefined) {
    dictation.scopeOwner.profile = current.profile
  }

  return true
}

export function useVoiceRecorder({
  onDictationChange,
  onTranscribeAudio,
  focusInput,
  onTranscript,
  onTranscriptAndSend,
  owner
}: VoiceRecorderOptions) {
  const { t } = useI18n()
  const voiceCopy = t.notifications.voice
  const { handle, levelStore, recording } = useMicRecorder(voiceCopy)
  // The scope's session owner (a Bot tile's own connection + profile); the
  // main composer leaves it unset and the ambient scope fills it at mic-open.
  const scope = useComposerScope()
  const { connectionId: ownerConnectionId, profile: ownerProfile } = owner ?? scope
  const ownerUnresolved = owner ? false : scope.ownerUnresolved
  const ownerRef = useRef({ connectionId: ownerConnectionId, profile: ownerProfile })
  ownerRef.current = { connectionId: ownerConnectionId, profile: ownerProfile }
  const ownerUnresolvedRef = useRef(Boolean(ownerUnresolved))
  ownerUnresolvedRef.current = Boolean(ownerUnresolved)
  const [voiceStatus, setVoiceStatus] = useState<VoiceStatus>('idle')
  const [elapsedSeconds, setElapsedSeconds] = useState(0)
  const [partial, setPartial] = useState('')
  const startedAtRef = useRef(0)
  const intervalRef = useRef<number | null>(null)
  // performance.now() when the take hits its cap; null = no cap.
  const deadlineRef = useRef<number | null>(null)
  // The live dictation. stop() awaits its warm-up before transcribing (a cold
  // model load must not run inside the transcription request's decode
  // budget, #105955) and checks it is still the live one after every await:
  // unmount clears it, so a warm-up or transcript settling afterwards cannot
  // transcribe, insert text or move focus.
  const dictationRef = useRef<Dictation | null>(null)
  // A permission prompt owns the mic before the UI can report recording.
  const hasDictation = useCallback(() => dictationRef.current !== null, [])

  const clearTimers = () => {
    if (intervalRef.current) {
      window.clearInterval(intervalRef.current)
      intervalRef.current = null
    }

    deadlineRef.current = null
  }

  // One 250 ms tick drives the elapsed readout and the cap. Comparing a
  // deadline on the tick has no setTimeout ceiling (2^31 ms), so a cap of
  // days stays that long, and the monotonic clock ignores wall-clock jumps.
  const tick = () => {
    const now = performance.now()

    setElapsedSeconds((now - startedAtRef.current) / 1000)

    if (deadlineRef.current !== null && now >= deadlineRef.current) {
      void stop()
    }
  }

  const releaseLeaseOnce = (dictation: Dictation) => {
    if (!dictation.leaseAcquired) {
      return
    }

    dictation.leaseAcquired = false
    void syncSttLease(VOICE_INPUT_LEASE, false, dictation.owner)
  }

  useEffect(
    () => () => {
      clearTimers()
      const dictation = dictationRef.current
      dictationRef.current = null

      if (dictation) {
        dictation.revoked = true
        releaseLeaseOnce(dictation)
        void dictation.live?.().then(session => session?.cancel())
      }
    },
    []
  )

  const stop = (andSend = false, quiet = false): Promise<void> => {
    const dictation = dictationRef.current

    if (!dictation) {
      return Promise.resolve()
    }

    dictation.stopping ??= stopTake(dictation, andSend, quiet)

    return dictation.stopping
  }

  // `quiet`: a take turned off for another reason (a call starting) says nothing about silence.
  const stopTake = async (dictation: Dictation, andSend: boolean, quiet: boolean) => {
    const live = () =>
      dictationRef.current === dictation &&
      confirmDictationOwner(ownerRef.current, ownerUnresolvedRef.current, dictation)

    if (dictation.opening) {
      await dictation.opening.catch(() => undefined) // start reports the failure and retires the take
      if (!live()) {
        return
      }
    }

    clearTimers()
    const result = await handle.stop()
    const teardownIfCurrent = () => {
      if (dictationRef.current === dictation) {
        finish(dictation)
        setVoiceStatus('idle')
      }
    }
    // An empty take never reaches the draft: `insertText('')` appends a stray newline in BOTH
    // composers. Stop-and-send is the one path that still acts on an empty transcript (it sends
    // whatever the person already typed); plain stop just closes silently.
    const settle = (text: string) => {
      if (andSend) {
        onTranscriptAndSend?.(text)

        return
      }

      if (text.trim()) {
        onTranscript(text)
      }
    }

    if (!live()) {
      teardownIfCurrent()

      return // unmounted, cancelled, or lost ownership while the recorder stopped
    }

    if (!result || !onTranscribeAudio) {
      settle('')
      finish(dictation)
      setVoiceStatus('idle')

      return
    }

    setVoiceStatus('transcribing')

    try {
      // Readiness first: let the mic-open warm-up settle before handing the
      // clip to transcription, so a cold model load no longer runs inside the
      // transcription request's timeout (#105955). syncSttLease never rejects,
      // and its budget is the lease request's own 180 s timeout.
      await dictation.warmup

      if (!live()) {
        return
      }

      let transcript = await liveTranscript(dictation, live)

      if (!live()) {
        return
      }

      if (transcript === null) {
        transcript = (await onTranscribeAudio(result.audio, dictation.owner)).trim()
      }

      if (!live()) {
        return
      }

      if (!transcript && !quiet) {
        notify({ kind: 'warning', title: voiceCopy.noSpeechDetected, message: voiceCopy.tryRecordingAgain })
      }

      settle(transcript)
    } catch (error) {
      if (live()) {
        notifyError(error, voiceCopy.transcriptionFailed)
      }
    } finally {
      if (live()) {
        finish(dictation)
        setVoiceStatus('idle')
        focusInput()
      } else {
        teardownIfCurrent()
      }
    }
  }

  // The live session's final text, or null to transcribe the recorded blob instead (no session,
  // socket failure, or an empty result over a take the recorder kept).
  const liveTranscript = async (dictation: Dictation, isLive: () => boolean): Promise<null | string> => {
    const session = await dictation.live?.()

    if (!session || !isLive() || dictation.liveComplete?.() === false) {
      session?.cancel()

      return null
    }

    try {
      return (await session.stop()) || null
    } catch {
      return null
    }
  }

  // The transcript settled (or failed): this dictation no longer needs the
  // engine held. Released to the owner that acquired it. The backend keeps the
  // shared model resident regardless.
  const finish = (dictation: Dictation) => {
    if (dictationRef.current === dictation) {
      dictationRef.current = null
      onDictationChange?.(false)
      setPartial('')
    }
    void dictation.live?.().then(session => session?.cancel())
    releaseLeaseOnce(dictation)
  }

  const start = async () => {
    if (ownerUnresolvedRef.current) {
      return
    }

    if (!onTranscribeAudio) {
      notify({ kind: 'warning', title: voiceCopy.unavailable, message: voiceCopy.transcriptionUnavailable })

      return
    }

    if (dictationRef.current) {
      return
    }

    const startScopeOwner: ScopeOwner = {
      connectionId: ownerRef.current.connectionId,
      profile: ownerRef.current.profile
    }
    const owner = resolveOwnerNow(startScopeOwner)

    let dictation: Dictation
    const ownerConfirmed = () => confirmDictationOwner(ownerRef.current, ownerUnresolvedRef.current, dictation)
    const stream = liveStream(owner, ownerConfirmed, () => dictationRef.current === dictation)
    dictation = {
      live: stream.session,
      liveComplete: stream.complete,
      owner,
      scopeOwner: startScopeOwner,
      warmup: Promise.resolve()
    }
    dictationRef.current = dictation
    onDictationChange?.(true)

    try {
      const ownerCap = readOwnerCap(owner)

      dictation.opening = handle.start({
        // useMicRecorder already closed the mic: return to idle like a failed start, or an
        // uncapped take would sit in `recording` with no way to stop or restart it.
        onError: error => {
          if (dictationRef.current === dictation) {
            clearTimers()
            finish(dictation)
            setVoiceStatus('idle')
          }

          notifyError(error, voiceCopy.recordingFailed)
        },
        // The OS ended the capture (device switch, another app took the mic): settle what was heard.
        onCaptureEnded: () => void stop(),
        onPcm: stream.push,
        onPcmRate: stream.open
      })
      await dictation.opening
      dictation.opening = undefined

      if (dictationRef.current !== dictation || !ownerConfirmed()) {
        dictation.revoked = true

        if (dictationRef.current === dictation) {
          handle.cancel()
          finish(dictation)
          setVoiceStatus('idle')
        } else {
          // Only tear down the shared mic handle when no replacement take owns it.
          if (!dictationRef.current) {
            handle.cancel()
          }

          void dictation.live?.().then(session => session?.cancel())
          releaseLeaseOnce(dictation)
        }

        return
      }

      // The mic is open, so a transcript is coming: warm the backend's STT
      // engine now so a cold local model loads while the user is still
      // speaking instead of inside the transcription timeout (#105955).
      // Fire-and-forget for the MIC UX — but keep the promise: stop() awaits
      // it as the readiness barrier before transcription (see above).
      dictation.leaseAcquired = true
      dictation.warmup = syncSttLease(VOICE_INPUT_LEASE, true, owner)
      startedAtRef.current = performance.now()
      setPartial('')
      setElapsedSeconds(0)
      setVoiceStatus('recording')
      recordFeatureUse('voice_dictation')

      // `0` = no cap: the take runs until the user stops it, as in the CLI and TUI.
      const applyCap = (seconds: number) => {
        deadlineRef.current = seconds > 0 ? startedAtRef.current + Math.max(1, Math.trunc(seconds)) * 1000 : null
      }

      // The owner's last known cap until its config answers; the cap still
      // counts from mic-open, and stop() clears the tick, so a late answer
      // only retargets a take that is still running for its confirmed owner.
      applyCap(knownVoiceMaxRecordingSeconds(owner))
      intervalRef.current = window.setInterval(tick, 250)
      void ownerCap.then(seconds => {
        if (seconds !== null && dictationRef.current === dictation && intervalRef.current && ownerConfirmed()) {
          applyCap(seconds)
        }
      })
    } catch (error) {
      if (dictationRef.current !== dictation) {
        return
      }

      finish(dictation)
      setVoiceStatus('idle')
      notifyError(error, voiceCopy.recordingFailed)
    }
  }

  // Live dictation plumbing for one take: chunks captured before the socket opens are buffered
  // (bounded) and flushed, so the first words reach the provider too. `session()` is null when the
  // host has no live wire, or when the meter never reported a rate (no PCM tap this take).
  const liveStream = (owner: ResolvedOwner, ownerConfirmed: () => boolean, isCurrent: () => boolean) => {
    const isActive = () => isCurrent() && ownerConfirmed()
    let session: DictationStreamSession | null = null
    let settled = false
    let overflowed = false
    let buffered: ArrayBuffer[] = []
    let opening: Promise<DictationStreamSession | null> | null = null

    const onPartial = (text: string) => {
      if (isActive()) {
        setPartial(text)
      }
    }

    const open = (sampleRate: number) => {
      if (!isActive()) {
        return
      }

      opening = (async () => {
        // The same per-agent gate as every transcription: audio streams to the provider only when
        // this agent's speech-to-text is on now. Closed, the clip's own transcription refuses.
        const [config, gate] = await Promise.all([
          fetchVoiceClientConfigFor(owner).catch(() => null),
          readOwnerSttGate(owner)
        ])

        if (!isActive()) {
          buffered = []
          settled = true

          return null
        }

        // No live wire: the host's re-transcribe preview still shows the words (the clip stays the text).
        const stt = gate === 'on' ? config?.stt : undefined
        const opened =
          stt?.streaming || stt?.preview
            ? await openDictationStream(owner, sampleRate, onPartial, 'dictation', !stt.streaming)
            : null

        if (!isActive()) {
          opened?.cancel()
          buffered = []
          settled = true

          return null
        }

        for (const chunk of opened ? buffered : []) {
          opened!.pushAudio(chunk)
        }

        buffered = []
        settled = true
        session = opened

        return opened
      })()
    }

    const push = (chunk: ArrayBuffer) => {
      if (!isActive()) {
        if (session) {
          session.cancel()
          session = null
        }

        buffered = []
        settled = true

        return
      }

      if (session) {
        session.pushAudio(chunk)
      } else if (!settled && buffered.length < 64) {
        buffered.push(chunk)
      } else if (!settled) {
        overflowed = true
      }
    }

    return { complete: () => !overflowed, open, push, session: () => opening ?? Promise.resolve(null) }
  }

  // Dismiss a take without transcribing it (the strip's × and Esc). The mic closes, the audio is
  // discarded, and the STT lease is released exactly as a normal finish would.
  const cancel = () => {
    clearTimers()
    const dictation = dictationRef.current
    setVoiceStatus('idle')
    // Synchronous teardown: the next dictation must not race the old MediaRecorder's onstop
    // ("Capture already started" AbortError on a quick re-click).
    handle.cancel()

    if (dictation) {
      dictation.revoked = true
      finish(dictation)
    }
  }

  // Cancel an active dictation synchronously on commit if ownership becomes uncertain or changes
  // to a different owner. Same-owner narrowing (e.g. fresh-draft -> created-session handoff) and
  // irrelevant/ambient rerenders keep the take bound to its opening owner and cap.
  const cancelRef = useRef(cancel)
  cancelRef.current = cancel
  useLayoutEffect(() => {
    const dictation = dictationRef.current

    if (!dictation) {
      return
    }

    if (
      !confirmDictationOwner(
        { connectionId: ownerConnectionId, profile: ownerProfile },
        Boolean(ownerUnresolved),
        dictation
      )
    ) {
      cancelRef.current()
    }
  }, [ownerConnectionId, ownerProfile, ownerUnresolved])

  // Dictation is one on/off switch: on streams the words in, off leaves the transcript in the draft.
  const dictate = () => {
    if (recording) {
      void stop()
    } else if (voiceStatus === 'idle') {
      void start()
    }
  }

  /** Turn dictation off for a hand-off (a call starting): resolves once the mic is released and the
   *  take's transcript is in the draft, or at once when nothing is being dictated. Never sends. */
  const finishDictation = (superseded = false): Promise<void> => {
    // A different composer already owns voice. Retire a pending open now, before
    // it can publish `recording` and reclaim the mic. An open take still goes
    // to its original draft, as does a same-composer handoff to Talk.
    if (superseded && dictationRef.current?.opening) {
      cancel()

      return Promise.resolve()
    }

    return stop(false, true)
  }

  const stopAndSend = () => {
    if (voiceStatus === 'recording') {
      void stop(true)
    }
  }

  const voiceActivityState: VoiceActivityState = {
    elapsedSeconds,
    levelStore,
    partial,
    status: voiceStatus
  }

  return { cancel, dictate, finishDictation, hasDictation, stopAndSend, voiceActivityState, voiceStatus }
}

/** The dictation owner's cap. Bot tiles can outlive foreground profile changes, so it comes from
 *  the same pinned owner as STT, read alongside the mic: a slow or unreachable backend must not
 *  delay or block the take. null when the read fails (the take keeps the last known cap). */
async function readOwnerCap(owner: ResolvedOwner): Promise<null | number> {
  try {
    return rememberVoiceMaxRecordingSeconds(owner, await hermesApiAs<Record<string, unknown>>(owner, { path: '/api/config' }))
  } catch {
    return null
  }
}
