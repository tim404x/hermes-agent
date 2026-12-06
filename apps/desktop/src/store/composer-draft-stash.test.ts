// @vitest-environment jsdom
import { afterEach, expect, it, vi } from 'vitest'

import type * as ComposerStore from './composer'
import { clearSessionDraft, SESSION_DRAFTS_STORAGE_KEY, stashSessionDraft, takeSessionDraft } from './composer'
import { DRAFT_STASH_STORAGE_KEY } from './composer-draft-stash'

// Two windows share localStorage, but each reads its own copy and gets the
// other's writes milliseconds later. A second module instance is the other
// window; restoring the storage it loaded with before it writes makes its
// write come from that stale copy, exactly as a write landing in that gap does.
const ALPHA = 'stash-race-alpha'
const GAMMA = 'stash-race-gamma'

const storageKeys = () =>
  Array.from({ length: window.localStorage.length }, (_, index) => window.localStorage.key(index)!)

function snapshotStorage(): Record<string, string> {
  return Object.fromEntries(storageKeys().map(key => [key, window.localStorage.getItem(key)!]))
}

function restoreStorage(snapshot: Record<string, string>) {
  window.localStorage.clear()

  for (const [key, value] of Object.entries(snapshot)) {
    window.localStorage.setItem(key, value)
  }
}

// The other window writes from `stale`; then this window hears about every key it changed.
async function otherWindowWritesFrom(stale: Record<string, string>, write: (other: typeof ComposerStore) => void) {
  const before = snapshotStorage()
  restoreStorage(stale)
  vi.resetModules()
  const other = await import('./composer')
  write(other)

  for (const key of new Set([...Object.keys(before), ...storageKeys()])) {
    if (before[key] !== window.localStorage.getItem(key)) {
      window.dispatchEvent(new StorageEvent('storage', { key }))
    }
  }
}

async function reopen(): Promise<typeof ComposerStore> {
  vi.resetModules()

  return import('./composer')
}

afterEach(() => {
  vi.restoreAllMocks()
  clearSessionDraft(ALPHA)
  clearSessionDraft(GAMMA)
  window.localStorage.clear()
  window.sessionStorage.clear()
  window.history.replaceState({}, '', '/')
})

it("another window's write from a stale copy neither drops nor revives this window's draft", async () => {
  // Saved here while the other window's copy predates it: its write must not drop it.
  const beforeSave = snapshotStorage()
  stashSessionDraft(ALPHA, 'alpha draft', [])
  await otherWindowWritesFrom(beforeSave, other => other.stashSessionDraft(GAMMA, 'gamma draft', []))

  expect(takeSessionDraft(ALPHA).text).toBe('alpha draft')
  expect(takeSessionDraft(GAMMA).text).toBe('gamma draft')
  vi.resetModules()
  expect((await import('./composer')).takeSessionDraft(ALPHA).text).toBe('alpha draft')

  // Cleared (sent) here while the other window's copy still holds it: its write must not bring it back.
  const beforeClear = snapshotStorage()
  clearSessionDraft(ALPHA)
  await otherWindowWritesFrom(beforeClear, other => other.stashSessionDraft(GAMMA, 'gamma edited', []))

  expect(takeSessionDraft(ALPHA).text).toBe('')
  expect(takeSessionDraft(GAMMA).text).toBe('gamma edited')
  vi.resetModules()
  const reopened = await import('./composer')
  expect(reopened.takeSessionDraft(ALPHA).text).toBe('')
  expect(reopened.takeSessionDraft(GAMMA).text).toBe('gamma edited')
})

it('a draft saved after the system clock jumps back is not evicted by the cap on its own save', async () => {
  window.localStorage.clear()
  const start = 1_800_000_000_000
  let now = start
  vi.spyOn(Date, 'now').mockImplementation(() => now)
  let store = await reopen()

  for (let index = 0; index < 50; index++) {
    now = start + index * 1000
    store.stashSessionDraft(`old-${index}`, `old ${index}`, [])
  }

  now = start - 3_600_000
  store.stashSessionDraft('after-jump', 'typed after the jump', [])
  store = await reopen()

  expect(store.takeSessionDraft('after-jump').text).toBe('typed after the jump')
  expect(store.takeSessionDraft('old-0').text).toBe('')
})

it('after a downgrade and re-upgrade, what the older build edited, sent and typed sticks', async () => {
  // The older build reads and writes only the legacy list: it edited A, sent B and typed C.
  window.localStorage.clear()
  let store = await reopen()
  store.stashSessionDraft('A', 'a before', [])
  store.stashSessionDraft('B', 'b sent in the older build', [])
  window.localStorage.setItem(SESSION_DRAFTS_STORAGE_KEY, JSON.stringify({ A: 'a edited there', C: 'c typed there' }))

  for (let boot = 0; boot < 2; boot++) {
    store = await reopen()
    expect(['A', 'B', 'C'].map(key => store.takeSessionDraft(key).text)).toEqual([
      'a edited there',
      '',
      'c typed there'
    ])
  }
})

it("a boot between two windows' unfinished mirror writes does not revive a sent draft", async () => {
  // This window sends ALPHA while the other window, from a copy that still holds
  // it, saves GAMMA: the other's legacy list lands last, this window's stash last.
  window.localStorage.clear()
  stashSessionDraft(ALPHA, 'sent here', [])
  const beforeSend = snapshotStorage()
  clearSessionDraft(ALPHA)
  const afterSend = snapshotStorage()
  restoreStorage(beforeSend)
  vi.resetModules()
  ;(await import('./composer')).stashSessionDraft(GAMMA, 'gamma there', [])
  restoreStorage({ ...afterSend, ...snapshotStorage(), [DRAFT_STASH_STORAGE_KEY]: afterSend[DRAFT_STASH_STORAGE_KEY]! })

  expect((await reopen()).takeSessionDraft(ALPHA).text).toBe('')
})

it('an unreadable legacy list leaves the stash drafts alone', async () => {
  window.localStorage.clear()
  stashSessionDraft(ALPHA, 'kept', [])
  window.localStorage.setItem(SESSION_DRAFTS_STORAGE_KEY, '{not json')

  expect((await reopen()).takeSessionDraft(ALPHA).text).toBe('kept')
})

it('persists the __new__ draft owner profile & connectionId across reload only while unsent text exists', async () => {
  window.localStorage.clear()
  const { readCurrentFreshDraftOwner, rekeyFreshDraftOwner, writeCurrentFreshDraftOwner } = await import(
    './composer-draft-stash'
  )
  const store = await reopen()
  const key = store.rotateFreshDraftKey()
  writeCurrentFreshDraftOwner({ connectionId: '127-0-0-1-7777', profile: 'delta' })
  // No unsent text yet: clean launch must not hijack startup profile
  expect(readCurrentFreshDraftOwner()).toBeNull()

  // User types unsent text in Delta's fresh draft
  store.stashSessionDraft(key, 'Hey Delta', [])
  expect(readCurrentFreshDraftOwner()).toEqual({
    connectionId: '127-0-0-1-7777',
    draftKey: key,
    profile: 'delta'
  })

  // Rotating draft key keeps the pinned owner bound to the new key
  const nextKey = store.rotateFreshDraftKey()
  rekeyFreshDraftOwner(key, nextKey)
  store.stashSessionDraft(nextKey, 'Hey Delta again', [])
  expect(readCurrentFreshDraftOwner()).toEqual({
    connectionId: '127-0-0-1-7777',
    draftKey: nextKey,
    profile: 'delta'
  })

  // Clearing the draft text drops the restored owner on next boot
  store.clearSessionDraft(nextKey)
  expect(readCurrentFreshDraftOwner()).toBeNull()
})

it('isolates fresh-draft owners across windows sharing localStorage using per-draft-key entries', async () => {
  window.localStorage.clear()
  window.sessionStorage.clear()
  const {
    FRESH_DRAFT_KEY_STORAGE_KEY,
    FRESH_DRAFT_OWNER_ENTRY_PREFIX,
    FRESH_DRAFT_OWNER_STORAGE_KEY,
    readCurrentFreshDraftOwner,
    writeActiveFreshDraftKey,
    writeCurrentFreshDraftOwner
  } = await import('./composer-draft-stash')
  const store = await reopen()

  // Window A (primary) creates its own draft key, pins Delta, and types an unsent draft.
  const keyA = store.rotateFreshDraftKey()
  writeCurrentFreshDraftOwner({ connectionId: 'vps-1', profile: 'delta', routeExplicit: true, targetProfile: 'delta' })
  store.stashSessionDraft(keyA, 'Window A draft for Delta', [])
  expect(window.sessionStorage.getItem(FRESH_DRAFT_KEY_STORAGE_KEY)).toBe(keyA)
  expect(window.localStorage.getItem(`${FRESH_DRAFT_OWNER_ENTRY_PREFIX}${keyA}`)).toBeTruthy()
  // Primary window also mirrors the legacy single-slot entry for downgrade compatibility.
  expect(JSON.parse(window.localStorage.getItem(FRESH_DRAFT_OWNER_STORAGE_KEY)!)).toEqual({
    connectionId: 'vps-1',
    draftKey: keyA,
    profile: 'delta',
    routeExplicit: true,
    targetProfile: 'delta'
  })

  // Concurrent write from Window B (separate draft key) writes its own localStorage entry
  // and never performs a read-modify-write against Window A's entry.
  window.history.replaceState({}, '', '/?peer=1')
  window.sessionStorage.clear()
  const windowB = await reopen()
  const keyB = windowB.$freshDraftKey.get()
  expect(keyB).not.toBe(keyA)
  writeCurrentFreshDraftOwner({ connectionId: 'vps-2', profile: 'omega' })
  windowB.stashSessionDraft(keyB, 'Window B draft for Omega', [])
  expect(window.localStorage.getItem(`${FRESH_DRAFT_OWNER_ENTRY_PREFIX}${keyB}`)).toBeTruthy()
  expect(readCurrentFreshDraftOwner()).toEqual({
    connectionId: 'vps-2',
    draftKey: keyB,
    profile: 'omega'
  })
  // Peer write must not overwrite the primary's legacy single-slot mirror or primary draft key.
  expect(window.localStorage.getItem(FRESH_DRAFT_KEY_STORAGE_KEY)).toBe(keyA)
  expect(JSON.parse(window.localStorage.getItem(FRESH_DRAFT_OWNER_STORAGE_KEY)!)).toMatchObject({
    draftKey: keyA,
    profile: 'delta'
  })

  // Window B clearing its draft deletes only keyB's entry, leaving Window A intact.
  windowB.clearSessionDraft(keyB)
  expect(readCurrentFreshDraftOwner()).toBeNull()
  expect(window.localStorage.getItem(`${FRESH_DRAFT_OWNER_ENTRY_PREFIX}${keyB}`)).toBeNull()
  expect(window.localStorage.getItem(`${FRESH_DRAFT_OWNER_ENTRY_PREFIX}${keyA}`)).toBeTruthy()

  // Back in Window A: reload recovers Delta untouched.
  window.history.replaceState({}, '', '/')
  window.sessionStorage.clear()
  writeActiveFreshDraftKey(keyA)
  expect(readCurrentFreshDraftOwner()).toEqual({
    connectionId: 'vps-1',
    draftKey: keyA,
    profile: 'delta',
    routeExplicit: true,
    targetProfile: 'delta'
  })
})

it('does not suffer lost updates when two windows write different draft owners concurrently', async () => {
  window.localStorage.clear()
  window.sessionStorage.clear()
  const {
    FRESH_DRAFT_OWNER_ENTRY_PREFIX,
    FRESH_DRAFT_OWNER_STORAGE_KEY,
    readCurrentFreshDraftOwner,
    writeCurrentFreshDraftOwner
  } = await import('./composer-draft-stash')
  const store = await reopen()
  const keyA = '__new__:concurrent-a'
  const keyB = '__new__:concurrent-b'
  store.stashSessionDraft(keyA, 'Draft A', [])
  store.stashSessionDraft(keyB, 'Draft B', [])

  // Each window writes its own per-draft-key entry rather than performing a
  // read-modify-write against a shared JSON map.
  const localSetSpy = vi.spyOn(window.localStorage, 'setItem')
  writeCurrentFreshDraftOwner({ connectionId: 'vps-a', profile: 'alpha' }, keyA)
  writeCurrentFreshDraftOwner({ connectionId: 'vps-b', profile: 'bravo' }, keyB)

  const localOwnerKeys = localSetSpy.mock.calls
    .map(([storageKey]) => storageKey)
    .filter(storageKey => storageKey.startsWith(FRESH_DRAFT_OWNER_ENTRY_PREFIX))

  expect(localOwnerKeys).toEqual([
    `${FRESH_DRAFT_OWNER_ENTRY_PREFIX}${keyA}`,
    `${FRESH_DRAFT_OWNER_ENTRY_PREFIX}${keyB}`
  ])
  expect(JSON.parse(window.localStorage.getItem(`${FRESH_DRAFT_OWNER_ENTRY_PREFIX}${keyA}`)!)).toMatchObject({
    connectionId: 'vps-a',
    draftKey: keyA,
    profile: 'alpha'
  })
  expect(JSON.parse(window.localStorage.getItem(`${FRESH_DRAFT_OWNER_ENTRY_PREFIX}${keyB}`)!)).toMatchObject({
    connectionId: 'vps-b',
    draftKey: keyB,
    profile: 'bravo'
  })
  expect(JSON.parse(window.sessionStorage.getItem(`${FRESH_DRAFT_OWNER_ENTRY_PREFIX}${keyA}`)!)).toMatchObject({
    connectionId: 'vps-a',
    draftKey: keyA,
    profile: 'alpha'
  })
  expect(JSON.parse(window.sessionStorage.getItem(`${FRESH_DRAFT_OWNER_ENTRY_PREFIX}${keyB}`)!)).toMatchObject({
    connectionId: 'vps-b',
    draftKey: keyB,
    profile: 'bravo'
  })
  // Neither write overwrites a shared v2 map in FRESH_DRAFT_OWNER_STORAGE_KEY.
  expect(window.localStorage.getItem(FRESH_DRAFT_OWNER_STORAGE_KEY)).toBeNull()
  expect(readCurrentFreshDraftOwner(undefined, keyA)).toEqual({
    connectionId: 'vps-a',
    draftKey: keyA,
    profile: 'alpha'
  })
  expect(readCurrentFreshDraftOwner(undefined, keyB)).toEqual({
    connectionId: 'vps-b',
    draftKey: keyB,
    profile: 'bravo'
  })
})

it('distinguishes profileWindow=1 pinned windows from ordinary ?profile= boot-seed New Windows', async () => {
  window.localStorage.clear()
  window.sessionStorage.clear()
  const {
    FRESH_DRAFT_KEY_STORAGE_KEY,
    FRESH_DRAFT_OWNER_STORAGE_KEY,
    readCurrentFreshDraftOwner,
    rekeyFreshDraftOwner,
    writeCurrentFreshDraftOwner
  } = await import('./composer-draft-stash')
  const mainStore = await reopen()

  const mainKey = mainStore.rotateFreshDraftKey()
  writeCurrentFreshDraftOwner({ connectionId: 'vps-1', profile: 'delta' })
  mainStore.stashSessionDraft(mainKey, 'Main window unsent draft', [])

  // 1) Ordinary New Window booted with ?profile=work as a boot seed (NO profileWindow=1):
  //    mints its own private draft key, never displays main's text, and DOES persist
  //    a later profile switch across same-window reloads.
  window.history.replaceState({}, '', '/?peer=1&profile=work&connectionId=vps-1')
  window.sessionStorage.clear()
  const ordinaryPeer = await reopen()
  const ordinaryPeerKey = ordinaryPeer.$freshDraftKey.get()
  expect(ordinaryPeerKey).not.toBe(mainKey)
  expect(ordinaryPeer.takeSessionDraft(null).text).toBe('')
  expect(readCurrentFreshDraftOwner()).toBeNull()

  // User switches this New Window to omega and types a draft.
  writeCurrentFreshDraftOwner({ connectionId: 'vps-2', profile: 'omega', routeExplicit: true, targetProfile: 'omega' })
  ordinaryPeer.stashSessionDraft(ordinaryPeerKey, 'Peer switched to Omega', [])
  expect(window.localStorage.getItem(FRESH_DRAFT_KEY_STORAGE_KEY)).toBe(mainKey)

  // Reloading this same New Window (sessionStorage preserved, URL still carries ?profile=work)
  // recovers Omega instead of reverting to the ?profile=work boot seed!
  const reloadedPeer = await reopen()
  expect(reloadedPeer.$freshDraftKey.get()).toBe(ordinaryPeerKey)
  expect(reloadedPeer.takeSessionDraft(null).text).toBe('Peer switched to Omega')
  expect(readCurrentFreshDraftOwner()).toEqual({
    connectionId: 'vps-2',
    draftKey: ordinaryPeerKey,
    profile: 'omega',
    routeExplicit: true,
    targetProfile: 'omega'
  })

  // 2) Truly pinned profile window (`profileWindow=1`) suppresses owner persistence completely.
  window.history.replaceState({}, '', '/?peer=1&profile=work&connectionId=vps-1&profileWindow=1')
  window.sessionStorage.clear()
  const pinnedPeer = await reopen()
  const pinnedKey = pinnedPeer.$freshDraftKey.get()
  expect(pinnedKey).not.toBe(mainKey)
  expect(pinnedKey).not.toBe(ordinaryPeerKey)
  expect(pinnedPeer.takeSessionDraft(null).text).toBe('')
  expect(readCurrentFreshDraftOwner()).toBeNull()

  const rotatedPinnedKey = pinnedPeer.rotateFreshDraftKey()
  writeCurrentFreshDraftOwner({ connectionId: 'local', profile: 'work' })
  writeCurrentFreshDraftOwner(null)
  rekeyFreshDraftOwner(mainKey, rotatedPinnedKey)
  expect(readCurrentFreshDraftOwner()).toBeNull()

  // Shared localStorage fallback key and legacy mirror still belong strictly to the main window.
  expect(window.localStorage.getItem(FRESH_DRAFT_KEY_STORAGE_KEY)).toBe(mainKey)
  expect(JSON.parse(window.localStorage.getItem(FRESH_DRAFT_OWNER_STORAGE_KEY)!)).toMatchObject({
    draftKey: mainKey,
    profile: 'delta'
  })

  // Main window cold restart (empty sessionStorage) still recovers Delta's owner.
  window.history.replaceState({}, '', '/')
  window.sessionStorage.clear()
  expect(readCurrentFreshDraftOwner()).toEqual({
    connectionId: 'vps-1',
    draftKey: mainKey,
    profile: 'delta'
  })
})

it('mints private draft keys for new peer and HUD windows so they never display primary unsent text', async () => {
  window.localStorage.clear()
  window.sessionStorage.clear()
  const { FRESH_DRAFT_KEY_STORAGE_KEY, readCurrentFreshDraftOwner, writeCurrentFreshDraftOwner } = await import(
    './composer-draft-stash'
  )

  const mainStore = await reopen()
  const mainKey = mainStore.rotateFreshDraftKey()
  writeCurrentFreshDraftOwner({ connectionId: 'vps-1', profile: 'delta' })
  mainStore.stashSessionDraft(mainKey, 'Primary secret unsent draft', [])

  for (const query of ['/?peer=1', '/?win=hud', '/?win=hud&profile=work', '/?win=secondary']) {
    window.history.replaceState({}, '', query)
    window.sessionStorage.clear()
    const auxStore = await reopen()
    const auxKey = auxStore.$freshDraftKey.get()

    expect(auxKey).not.toBe(mainKey)
    expect(auxKey.startsWith('__new__:')).toBe(true)
    expect(auxStore.takeSessionDraft(null).text).toBe('')
    expect(readCurrentFreshDraftOwner()).toBeNull()
    expect(window.localStorage.getItem(FRESH_DRAFT_KEY_STORAGE_KEY)).toBe(mainKey)
  }

  // Primary cold relaunch (empty sessionStorage on `/`) still adopts FRESH_DRAFT_KEY_STORAGE_KEY.
  window.history.replaceState({}, '', '/')
  window.sessionStorage.clear()
  const coldPrimary = await reopen()
  expect(coldPrimary.$freshDraftKey.get()).toBe(mainKey)
  expect(coldPrimary.takeSessionDraft(null).text).toBe('Primary secret unsent draft')
  expect(readCurrentFreshDraftOwner()).toEqual({
    connectionId: 'vps-1',
    draftKey: mainKey,
    profile: 'delta'
  })
})

it('recovers legacy single-slot v1 fresh-draft owner payloads on cold restart', async () => {
  window.localStorage.clear()
  window.sessionStorage.clear()
  const { FRESH_DRAFT_KEY_STORAGE_KEY, FRESH_DRAFT_OWNER_STORAGE_KEY, readCurrentFreshDraftOwner } = await import(
    './composer-draft-stash'
  )

  const legacyDraftKey = '__new__:legacy-v1'
  window.localStorage.setItem(FRESH_DRAFT_KEY_STORAGE_KEY, legacyDraftKey)
  window.localStorage.setItem(
    FRESH_DRAFT_OWNER_STORAGE_KEY,
    JSON.stringify({ connectionId: '127-0-0-1-7777', draftKey: legacyDraftKey, profile: 'delta' })
  )
  const store = await reopen()
  store.stashSessionDraft(legacyDraftKey, 'Carryover draft from older build', [])

  // Cold restart: sessionStorage cleared, falls back to localStorage key + v1 owner slot.
  window.sessionStorage.clear()
  expect(readCurrentFreshDraftOwner()).toEqual({
    connectionId: '127-0-0-1-7777',
    draftKey: legacyDraftKey,
    profile: 'delta'
  })
})
