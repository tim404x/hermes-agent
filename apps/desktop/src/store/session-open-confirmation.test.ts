import { afterEach, describe, expect, it } from 'vitest'

import {
  awaitSessionOpenConfirmation,
  clearSessionOpenConfirmation,
  hasSessionOpenConfirmationHold,
  holdSubmitsUntilConfirmed,
  peekSessionOpenConfirmation,
  type SessionOpenConfirmationVerdict
} from './session-open-confirmation'

function deferred<T>() {
  let resolve!: (value: T) => void
  let reject!: (error: Error) => void

  const promise = new Promise<T>((res, rej) => {
    resolve = res
    reject = rej
  })

  return { promise, reject, resolve }
}

afterEach(() => {
  clearSessionOpenConfirmation()
})

describe('session-open-confirmation hold store', () => {
  it('returns null with no hold registered', async () => {
    expect(hasSessionOpenConfirmationHold('sess-1')).toBe(false)
    await expect(awaitSessionOpenConfirmation('sess-1')).resolves.toBeNull()
  })

  it('holds until confirmed and then clears the hold', async () => {
    const scope = { connectionId: 'vps', targetProfile: 'neo' }
    const gate = deferred<SessionOpenConfirmationVerdict>()
    holdSubmitsUntilConfirmed('sess-1', gate.promise, scope)

    expect(hasSessionOpenConfirmationHold('sess-1', scope)).toBe(true)

    const waiting = awaitSessionOpenConfirmation('sess-1', scope)
    gate.resolve({ sessionId: 'sess-1', status: 'confirmed' })

    await expect(waiting).resolves.toEqual({ sessionId: 'sess-1', status: 'confirmed' })
    expect(hasSessionOpenConfirmationHold('sess-1', scope)).toBe(false)
  })

  it('isolates holds strictly by (connectionId, targetProfile, storedId) so cross-gateway same IDs never collide', async () => {
    const scopeA = { connectionId: 'conn-a', targetProfile: 'neo' }
    const scopeB = { connectionId: 'conn-b', targetProfile: 'neo' }
    const scopeOtherProfile = { connectionId: 'conn-a', targetProfile: 'maya' }

    const gateA = deferred<SessionOpenConfirmationVerdict>()
    holdSubmitsUntilConfirmed('shared-id', gateA.promise, scopeA)

    expect(hasSessionOpenConfirmationHold('shared-id', scopeA)).toBe(true)
    expect(hasSessionOpenConfirmationHold('shared-id', scopeB)).toBe(false)
    expect(hasSessionOpenConfirmationHold('shared-id', scopeOtherProfile)).toBe(false)
    await expect(awaitSessionOpenConfirmation('shared-id', scopeB)).resolves.toBeNull()

    // Failing on connection A does not block connection B or profile maya.
    gateA.resolve({ reason: 'conn-a unreachable', status: 'failed' })
    await expect(awaitSessionOpenConfirmation('shared-id', scopeA)).resolves.toEqual({
      reason: 'conn-a unreachable',
      status: 'failed'
    })
    expect(hasSessionOpenConfirmationHold('shared-id', scopeB)).toBe(false)

    // Clearing connection B does not clear connection A's latched failure.
    clearSessionOpenConfirmation('shared-id', scopeB)
    expect(hasSessionOpenConfirmationHold('shared-id', scopeA)).toBe(true)

    // Confirming connection B does not clear connection A.
    const gateB = deferred<SessionOpenConfirmationVerdict>()
    holdSubmitsUntilConfirmed('shared-id', gateB.promise, scopeB)
    gateB.resolve({ sessionId: 'shared-id', status: 'confirmed' })
    await expect(awaitSessionOpenConfirmation('shared-id', scopeB)).resolves.toEqual({
      sessionId: 'shared-id',
      status: 'confirmed'
    })
    expect(hasSessionOpenConfirmationHold('shared-id', scopeA)).toBe(true)
  })

  it('resolves redirected verdict for lineage-tip rotation', async () => {
    const scope = { connectionId: 'vps', targetProfile: 'neo' }
    const gate = deferred<SessionOpenConfirmationVerdict>()
    holdSubmitsUntilConfirmed('sess-old', gate.promise, scope)

    const waiting = awaitSessionOpenConfirmation('sess-old', scope)
    gate.resolve({ sessionId: 'sess-new-tip', status: 'redirected' })

    await expect(waiting).resolves.toEqual({ sessionId: 'sess-new-tip', status: 'redirected' })
    // Remains latched for any concurrent submit against the stale painted id until replaced/cleared.
    await expect(awaitSessionOpenConfirmation('sess-old', scope)).resolves.toEqual({
      sessionId: 'sess-new-tip',
      status: 'redirected'
    })
  })

  it('latches failed confirmations fail-closed until an authoritative reopen clears that exact scope and respects generation', async () => {
    const scopeGen1 = { connectionId: 'vps', generation: 1, targetProfile: 'neo' }
    const gate = deferred<SessionOpenConfirmationVerdict>()
    holdSubmitsUntilConfirmed('sess-1', gate.promise, scopeGen1)

    gate.reject(new Error('registry unreachable'))

    await expect(awaitSessionOpenConfirmation('sess-1', scopeGen1)).resolves.toEqual({
      reason: 'registry unreachable',
      status: 'failed'
    })
    // A subsequent submit still gets refused fail-closed.
    await expect(awaitSessionOpenConfirmation('sess-1', scopeGen1)).resolves.toEqual({
      reason: 'registry unreachable',
      status: 'failed'
    })

    // Authoritative reopen with a newer generation retires the prior failed hold.
    clearSessionOpenConfirmation('sess-1', { connectionId: 'vps', generation: 2, targetProfile: 'neo' })
    expect(hasSessionOpenConfirmationHold('sess-1', scopeGen1)).toBe(false)

    // Conversely, an older generation cannot clear a newer open's hold.
    const gateGen5 = deferred<SessionOpenConfirmationVerdict>()
    holdSubmitsUntilConfirmed('sess-1', gateGen5.promise, { connectionId: 'vps', generation: 5, targetProfile: 'neo' })
    clearSessionOpenConfirmation('sess-1', { connectionId: 'vps', generation: 4, targetProfile: 'neo' })
    expect(hasSessionOpenConfirmationHold('sess-1', { connectionId: 'vps', targetProfile: 'neo' })).toBe(true)

    gateGen5.resolve({ sessionId: 'sess-1', status: 'confirmed' })
    await expect(awaitSessionOpenConfirmation('sess-1', { connectionId: 'vps', targetProfile: 'neo' })).resolves.toEqual({
      sessionId: 'sess-1',
      status: 'confirmed'
    })
  })

  it('keeps a superseded unconfirmed hold guarded (failed/superseded) instead of deleting it to unguarded no-hold', async () => {
    const scope = { connectionId: 'vps', generation: 1, targetProfile: 'neo' }
    const gate = deferred<SessionOpenConfirmationVerdict>()
    holdSubmitsUntilConfirmed('sess-unconfirmed', gate.promise, scope)

    expect(peekSessionOpenConfirmation('sess-unconfirmed', scope)).toBe('pending')

    // On supersession, mark superseded/failed — NEVER delete to no-hold while the preview could drain!
    gate.resolve({ reason: 'Superseded by a newer selection', status: 'failed', superseded: true })
    await expect(awaitSessionOpenConfirmation('sess-unconfirmed', scope)).resolves.toEqual({
      reason: 'Superseded by a newer selection',
      status: 'failed',
      superseded: true
    })
    expect(hasSessionOpenConfirmationHold('sess-unconfirmed', scope)).toBe(true)
    expect(peekSessionOpenConfirmation('sess-unconfirmed', scope)).toEqual({
      reason: 'Superseded by a newer selection',
      status: 'failed',
      superseded: true
    })
  })

  it('disposer of a superseded hold does not clear a newer hold for the same session', async () => {
    const scope = { connectionId: 'vps', targetProfile: 'neo' }
    const first = deferred<SessionOpenConfirmationVerdict>()
    const second = deferred<SessionOpenConfirmationVerdict>()

    const disposeFirst = holdSubmitsUntilConfirmed('sess-1', first.promise, { ...scope, generation: 1 })
    holdSubmitsUntilConfirmed('sess-1', second.promise, { ...scope, generation: 2 })

    disposeFirst()
    expect(hasSessionOpenConfirmationHold('sess-1', scope)).toBe(true)

    second.resolve({ sessionId: 'sess-1', status: 'confirmed' })
    await expect(awaitSessionOpenConfirmation('sess-1', scope)).resolves.toEqual({
      sessionId: 'sess-1',
      status: 'confirmed'
    })
  })
})
