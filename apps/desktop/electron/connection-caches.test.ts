import assert from 'node:assert/strict'

import { beforeEach, test } from 'vitest'

import {
  commitSshProbeInventory,
  connectionCacheGeneration,
  connectionInstallIds,
  evictConnectionCaches,
  rosterSourceErrors,
  sshInventoryAttemptedAt,
  sshRosterCache
} from './connection-caches'
import { shouldRetrySshInventory } from './connection-registry'

beforeEach(() => {
  sshRosterCache.clear()
  sshInventoryAttemptedAt.clear()
  connectionInstallIds.clear()
  rosterSourceErrors.clear()
})

function seed(id: string) {
  sshRosterCache.set(id, ['default', 'dixie'])
  sshInventoryAttemptedAt.set(id, Date.now())
  connectionInstallIds.set(id, { id: 'aaa', ts: Date.now() })
  rosterSourceErrors.set(id, 'previous failure')
}

test('evicting a connection id forgets every cache keyed by it', () => {
  seed('mac-mini')
  seed('spark')

  evictConnectionCaches('mac-mini')

  // Nothing about the evicted id survives in ANY connection-scoped cache. A cache added later
  // and not registered in the module would fail this by omission.
  assert.equal(sshRosterCache.has('mac-mini'), false)
  assert.equal(sshInventoryAttemptedAt.has('mac-mini'), false)
  assert.equal(connectionInstallIds.has('mac-mini'), false)
  assert.equal(rosterSourceErrors.has('mac-mini'), false)

  // Its neighbours are untouched.
  assert.deepEqual(sshRosterCache.get('spark'), ['default', 'dixie'])
  assert.equal(connectionInstallIds.get('spark')?.id, 'aaa')
  assert.equal(rosterSourceErrors.get('spark'), 'previous failure')
})

test('an evicted id enumerates from the live target again instead of serving the old one', () => {
  // The reason eviction matters: a cached success is never retried, so without it a recycled or
  // re-pointed id keeps answering with the previous machine's inventory for the whole session.
  seed('mac-mini')
  assert.equal(
    shouldRetrySshInventory(sshRosterCache.has('mac-mini'), sshInventoryAttemptedAt.get('mac-mini'), Date.now()),
    false
  )

  evictConnectionCaches('mac-mini')

  assert.equal(
    shouldRetrySshInventory(sshRosterCache.has('mac-mini'), sshInventoryAttemptedAt.get('mac-mini'), Date.now()),
    true
  )
})

test('evicting an unknown or empty id is a no-op', () => {
  seed('mac-mini')

  for (const id of ['', 'never-registered', undefined as unknown as string]) {
    evictConnectionCaches(id)
  }

  assert.equal(sshRosterCache.size, 1)
  assert.equal(sshInventoryAttemptedAt.size, 1)
  assert.equal(connectionInstallIds.size, 1)
  assert.equal(rosterSourceErrors.size, 1)
})

test('stale late SSH probe after connection re-point does NOT overwrite profiles or installId', () => {
  const beforeTarget = {
    host: 'host-a.example',
    id: 'mac-mini',
    kind: 'ssh',
    port: 22,
    user: 'tim'
  }
  const repointedTarget = {
    host: 'host-b.example',
    id: 'mac-mini',
    kind: 'ssh',
    port: 22,
    user: 'tim'
  }

  // Capture generations BEFORE the slow SSH probe starts.
  const capturedCacheGen = 4
  const capturedConnGen = connectionCacheGeneration('mac-mini')

  // While the SSH probe to host-a is in flight, the connection is re-pointed to host-b!
  evictConnectionCaches('mac-mini')
  const newCacheGen = 5

  // Even if host-b already wrote its own fresh inventory (or is still empty):
  const committedStale = commitSshProbeInventory({
    capturedCacheGeneration: capturedCacheGen,
    capturedConnGeneration: capturedConnGen,
    connection: beforeTarget,
    currentCacheGeneration: newCacheGen,
    currentConnection: repointedTarget,
    installId: 'install-host-a',
    profiles: ['default', 'host-a-bot']
  })

  assert.equal(committedStale, false)
  assert.equal(sshRosterCache.has('mac-mini'), false)
  assert.equal(connectionInstallIds.has('mac-mini'), false)

  // Also reject when only the target changed (even if cache gen somehow matched).
  const committedTargetMismatch = commitSshProbeInventory({
    capturedCacheGeneration: newCacheGen,
    capturedConnGeneration: connectionCacheGeneration('mac-mini'),
    connection: beforeTarget,
    currentCacheGeneration: newCacheGen,
    currentConnection: repointedTarget,
    installId: 'install-host-a',
    profiles: ['default', 'host-a-bot']
  })

  assert.equal(committedTargetMismatch, false)
  assert.equal(sshRosterCache.has('mac-mini'), false)
  assert.equal(connectionInstallIds.has('mac-mini'), false)

  // A probe started AFTER the re-point with matching generations + target commits cleanly.
  const committedFresh = commitSshProbeInventory({
    capturedCacheGeneration: newCacheGen,
    capturedConnGeneration: connectionCacheGeneration('mac-mini'),
    connection: repointedTarget,
    currentCacheGeneration: newCacheGen,
    currentConnection: repointedTarget,
    installId: 'install-host-b',
    profiles: ['default', 'host-b-bot']
  })

  assert.equal(committedFresh, true)
  assert.deepEqual(sshRosterCache.get('mac-mini'), ['default', 'host-b-bot'])
  assert.equal(connectionInstallIds.get('mac-mini')?.id, 'install-host-b')
})
