/**
 * The shared draft stash every window of the app reads and writes.
 *
 * Each window keeps its own copy of localStorage, and another window's write
 * reaches it some milliseconds later. A window that wrote its whole draft
 * list from that copy dropped or reverted a draft the other window had just
 * saved, and the other window took the result as "sent elsewhere".
 *
 * So every draft carries the time it was last saved, and a cleared draft
 * leaves a timestamped marker for a while. Merging two copies keeps the newer
 * entry for each key (`newerEntry`). A window that sees storage holding an
 * older entry than the one it saved writes its own back, so a write made from
 * a stale copy cannot stick. The cap keeps the most recently saved drafts,
 * by those times, so every window drops the same ones.
 *
 * Times come from one clock across every key (`nextStashStamp`): the newest
 * stamp in the stash plus one when the wall clock reads earlier. After the
 * system clock jumps back, a draft saved then still sorts newest, so the cap
 * never evicts it on its own save.
 *
 * The authoritative copy is one key (`DRAFT_STASH_STORAGE_KEY`) so a read never
 * sees half of another window's write. The older `{ key: text }` list is still
 * written, before it, for older builds that only know that list. That list is
 * exactly the texts of the stash's drafts, so the stash is also the copy of the
 * list as this build last wrote it. An older build (after a downgrade) edits,
 * sends and adds drafts only in the list: at boot, a list that differs from
 * that copy was written there, and `adoptLegacyEdits` takes its changes (a key
 * gone from the list was sent or cleared there). Two windows writing in the
 * same instant can leave the list one write behind; the next stash write any
 * window hears about rewrites it (`healLegacyMirror`). Until then the list is
 * another window's mirror, not an older build's edit: every list this build
 * writes leaves a receipt keyed by its hash just before it, so a list with a
 * receipt is never adopted.
 */

import { randomUuid } from '@hermes/shared'

export const DRAFT_STASH_STORAGE_KEY = 'hermes:composer-drafts:v4'
export const FRESH_DRAFT_KEY_STORAGE_KEY = 'hermes.desktop.freshDraftKey'
export const FRESH_DRAFT_OWNER_STORAGE_KEY = 'hermes.desktop.freshDraftOwner'
export const FRESH_DRAFT_OWNER_ENTRY_PREFIX = 'hermes.desktop.freshDraftOwner:'

export interface PersistedFreshDraftOwner {
  connectionId: string | null
  draftKey: string
  legacy?: boolean
  profile: string
  routeExplicit?: boolean
  targetProfile?: string
}

interface StoredFreshDraftOwnerRecord extends PersistedFreshDraftOwner {
  updatedAt?: number
}

interface LegacyV2FreshDraftOwners {
  owners?: Record<string, unknown>
  version?: number
}

const MAX_FRESH_DRAFT_OWNERS = 50

export function createFreshDraftKey(): string {
  return `__new__:${randomUuid()}`
}

/** True ONLY for an explicit "Open profile in new window" (`profileWindow=1`).
 *  Ordinary New Window URLs (`?peer=1&profile=...`) use `?profile=` purely as
 *  a boot seed and must persist later profile switches across reloads. */
function isProfilePinnedWindow(): boolean {
  if (typeof window === 'undefined') {
    return false
  }

  try {
    const search = window.location?.search ?? ''

    return Boolean(search && new URLSearchParams(search).get('profileWindow') === '1')
  } catch {
    return false
  }
}

/** True for any non-primary window (peer New Window, HUD, secondary session,
 *  pop-out browser, watcher, or pinned profile window). Only the primary app
 *  window owns the shared cold-relaunch fallback keys in `localStorage`. */
function isNonPrimaryWindow(): boolean {
  if (typeof window === 'undefined') {
    return false
  }

  try {
    const search = window.location?.search ?? ''

    if (!search) {
      return false
    }

    const params = new URLSearchParams(search)

    return (
      params.get('peer') === '1' ||
      params.get('profileWindow') === '1' ||
      params.get('watch') === '1' ||
      Boolean(params.get('win')?.trim())
    )
  } catch {
    return false
  }
}

function freshDraftOwnerEntryKey(draftKey: string): string {
  return `${FRESH_DRAFT_OWNER_ENTRY_PREFIX}${draftKey}`
}

function readPrimaryFreshDraftKey(): string {
  try {
    return (window.localStorage.getItem(FRESH_DRAFT_KEY_STORAGE_KEY) ?? '').trim() || '__new__'
  } catch {
    return '__new__'
  }
}

/**
 * Resolve this window's active fresh-draft key.
 *
 * `sessionStorage` is per-window and survives reloads, so every Electron
 * renderer keeps its own draft key across reloads. Peer and auxiliary windows
 * (new windows, HUD, secondary, pinned profile windows) mint a private key
 * when `sessionStorage` is empty so they never adopt or display the primary
 * window's unsent text. The shared `localStorage` fallback is reserved
 * strictly for primary-window cold relaunch.
 */
export function readActiveFreshDraftKey(): string {
  if (typeof window === 'undefined') {
    return '__new__'
  }

  try {
    const sessionKey = (window.sessionStorage.getItem(FRESH_DRAFT_KEY_STORAGE_KEY) ?? '').trim()

    if (sessionKey) {
      return sessionKey
    }
  } catch {
    // sessionStorage disabled/unavailable: fall back below.
  }

  if (isNonPrimaryWindow()) {
    const minted = createFreshDraftKey()

    try {
      window.sessionStorage.setItem(FRESH_DRAFT_KEY_STORAGE_KEY, minted)
    } catch {
      // Best effort only.
    }

    return minted
  }

  const fallback = readPrimaryFreshDraftKey()

  try {
    window.sessionStorage.setItem(FRESH_DRAFT_KEY_STORAGE_KEY, fallback)
  } catch {
    // Best effort only.
  }

  return fallback
}

/** Persist this window's active fresh-draft key (always to per-window
 *  `sessionStorage`, and to `localStorage` strictly from the primary window
 *  for cold-restart recovery). */
export function writeActiveFreshDraftKey(key: string): void {
  if (typeof window === 'undefined') {
    return
  }

  const trimmed = key.trim()

  if (!trimmed) {
    return
  }

  try {
    window.sessionStorage.setItem(FRESH_DRAFT_KEY_STORAGE_KEY, trimmed)
  } catch {
    // Best effort only.
  }

  if (!isNonPrimaryWindow()) {
    try {
      window.localStorage.setItem(FRESH_DRAFT_KEY_STORAGE_KEY, trimmed)
    } catch {
      // Best effort only.
    }
  }
}

function normalizePersistedFreshDraftOwner(
  raw: unknown,
  fallbackDraftKey?: string
): PersistedFreshDraftOwner | null {
  if (!raw || typeof raw !== 'object') {
    return null
  }

  const parsed = raw as Partial<PersistedFreshDraftOwner>
  const profile = typeof parsed.profile === 'string' ? parsed.profile.trim() : ''
  const draftKey =
    (typeof parsed.draftKey === 'string' ? parsed.draftKey.trim() : '') || (fallbackDraftKey?.trim() ?? '')

  if (!profile || !draftKey) {
    return null
  }

  return {
    connectionId:
      typeof parsed.connectionId === 'string' && parsed.connectionId.trim() ? parsed.connectionId.trim() : null,
    draftKey,
    ...(parsed.legacy ? { legacy: true } : {}),
    profile,
    ...(parsed.routeExplicit ? { routeExplicit: true } : {}),
    ...(typeof parsed.targetProfile === 'string' && parsed.targetProfile.trim()
      ? { targetProfile: parsed.targetProfile.trim() }
      : {})
  }
}

function readOwnerFromStorage(storage: Storage, storageKey: string, expectedDraftKey: string): PersistedFreshDraftOwner | null {
  try {
    const raw = storage.getItem(storageKey)

    if (!raw) {
      return null
    }

    const normalized = normalizePersistedFreshDraftOwner(JSON.parse(raw), expectedDraftKey)

    return normalized && normalized.draftKey === expectedDraftKey ? normalized : null
  } catch {
    return null
  }
}

function readLegacyFreshDraftOwnerSlot(expectedDraftKey: string): PersistedFreshDraftOwner | null {
  try {
    const raw = window.localStorage.getItem(FRESH_DRAFT_OWNER_STORAGE_KEY)

    if (!raw) {
      return null
    }

    const parsed = JSON.parse(raw) as (Partial<PersistedFreshDraftOwner> & LegacyV2FreshDraftOwners) | null

    if (!parsed || typeof parsed !== 'object') {
      return null
    }

    // Read-only compatibility for any intermediate v2 map left on disk.
    if (parsed.owners && typeof parsed.owners === 'object' && !Array.isArray(parsed.owners)) {
      const normalized = normalizePersistedFreshDraftOwner(parsed.owners[expectedDraftKey], expectedDraftKey)

      return normalized && normalized.draftKey === expectedDraftKey ? normalized : null
    }

    const single = normalizePersistedFreshDraftOwner(parsed)

    return single && single.draftKey === expectedDraftKey ? single : null
  } catch {
    return null
  }
}

function readFreshDraftOwnerEntry(draftKey: string): PersistedFreshDraftOwner | null {
  if (typeof window === 'undefined' || !draftKey) {
    return null
  }

  const entryKey = freshDraftOwnerEntryKey(draftKey)

  return (
    readOwnerFromStorage(window.sessionStorage, entryKey, draftKey) ??
    readOwnerFromStorage(window.localStorage, entryKey, draftKey) ??
    readLegacyFreshDraftOwnerSlot(draftKey)
  )
}

function readOwnerRecordUpdatedAt(storageKey: string): number {
  try {
    const raw = window.localStorage.getItem(storageKey)

    if (!raw) {
      return 0
    }

    const parsed = JSON.parse(raw) as StoredFreshDraftOwnerRecord | null

    return typeof parsed?.updatedAt === 'number' && Number.isFinite(parsed.updatedAt) ? parsed.updatedAt : 0
  } catch {
    return 0
  }
}

/** Keep per-draft-key localStorage entries bounded without a shared JSON map:
 *  only prune stale entries once the key count exceeds MAX_FRESH_DRAFT_OWNERS,
 *  never touching `keepDraftKey`, the primary cold-relaunch key, or concurrent
 *  fresh writes. */
function pruneExcessFreshDraftOwnerEntries(keepDraftKey: string, legacyKey = 'hermes:composer-drafts:v3'): void {
  try {
    const storage = window.localStorage
    const ownerKeys: string[] = []

    for (let index = 0; index < storage.length; index++) {
      const key = storage.key(index)

      if (key?.startsWith(FRESH_DRAFT_OWNER_ENTRY_PREFIX)) {
        ownerKeys.push(key)
      }
    }

    if (ownerKeys.length <= MAX_FRESH_DRAFT_OWNERS) {
      return
    }

    const primaryKey = readPrimaryFreshDraftKey()
    const stash = hasDraftStash() ? readDraftStash() : readLegacyDrafts(legacyKey)
    const candidates = ownerKeys
      .map(storageKey => {
        const draftKey = storageKey.slice(FRESH_DRAFT_OWNER_ENTRY_PREFIX.length)
        const draft = stash.get(draftKey)
        const hasText = Boolean(draft && typeof draft.text === 'string' && draft.text)

        return { draftKey, hasText, storageKey, updatedAt: readOwnerRecordUpdatedAt(storageKey) }
      })
      .filter(item => item.draftKey !== keepDraftKey && item.draftKey !== primaryKey)
      .sort((a, b) => Number(a.hasText) - Number(b.hasText) || a.updatedAt - b.updatedAt)

    let remaining = ownerKeys.length

    for (const candidate of candidates) {
      if (remaining <= MAX_FRESH_DRAFT_OWNERS) {
        break
      }

      storage.removeItem(candidate.storageKey)
      remaining -= 1
    }
  } catch {
    // Best effort only.
  }
}

function writeFreshDraftOwnerEntry(
  payload: PersistedFreshDraftOwner,
  legacyKey = 'hermes:composer-drafts:v3'
): void {
  const entryKey = freshDraftOwnerEntryKey(payload.draftKey)
  const record: StoredFreshDraftOwnerRecord = { ...payload, updatedAt: Date.now() }
  const serializedRecord = JSON.stringify(record)

  try {
    window.sessionStorage.setItem(entryKey, serializedRecord)
  } catch {
    // Best effort only.
  }

  try {
    window.localStorage.setItem(entryKey, serializedRecord)
    pruneExcessFreshDraftOwnerEntries(payload.draftKey, legacyKey)
  } catch {
    // Storage full/disabled: sessionStorage above still preserves same-window reloads.
  }

  // Keep writing the legacy single-slot mirror strictly when the primary
  // window writes its own active key, for primary-window downgrade compatibility.
  if (!isNonPrimaryWindow() && payload.draftKey === readPrimaryFreshDraftKey()) {
    try {
      window.localStorage.setItem(FRESH_DRAFT_OWNER_STORAGE_KEY, JSON.stringify(payload))
    } catch {
      // Best effort only.
    }
  }
}

function removeFreshDraftOwnerEntry(draftKey: string): void {
  const entryKey = freshDraftOwnerEntryKey(draftKey)

  try {
    window.sessionStorage.removeItem(entryKey)
  } catch {
    // Best effort only.
  }

  try {
    window.localStorage.removeItem(entryKey)
  } catch {
    // Best effort only.
  }

  if (!isNonPrimaryWindow()) {
    try {
      const legacyMatches =
        draftKey === readPrimaryFreshDraftKey() || readLegacyFreshDraftOwnerSlot(draftKey) !== null

      if (legacyMatches) {
        window.localStorage.removeItem(FRESH_DRAFT_OWNER_STORAGE_KEY)
      }
    } catch {
      // Best effort only.
    }
  }
}

/** Read the persisted owner for this window's active `__new__` draft across
 *  reloads, ONLY when a non-empty unsent draft text exists for that exact draft
 *  key and this is not a pinned profile window (`profileWindow=1`). */
export function readCurrentFreshDraftOwner(
  legacyKey = 'hermes:composer-drafts:v3',
  explicitDraftKey?: string
): PersistedFreshDraftOwner | null {
  if (typeof window === 'undefined' || isProfilePinnedWindow()) {
    return null
  }

  try {
    const activeKey = explicitDraftKey?.trim() || readActiveFreshDraftKey()
    const entry = readFreshDraftOwnerEntry(activeKey)

    if (!entry) {
      return null
    }

    const stash = hasDraftStash() ? readDraftStash() : readLegacyDrafts(legacyKey)
    const draft = stash.get(activeKey)

    if (!draft || typeof draft.text !== 'string' || !draft.text) {
      return null
    }

    return entry
  } catch {
    return null
  }
}

export function writeCurrentFreshDraftOwner(
  owner: Omit<PersistedFreshDraftOwner, 'draftKey'> | null,
  explicitDraftKey?: string
): void {
  if (typeof window === 'undefined' || isProfilePinnedWindow()) {
    return
  }

  const activeKey = explicitDraftKey?.trim() || readActiveFreshDraftKey()

  if (!owner || !owner.profile.trim()) {
    removeFreshDraftOwnerEntry(activeKey)

    return
  }

  const payload: PersistedFreshDraftOwner = {
    connectionId: owner.connectionId?.trim() || null,
    draftKey: activeKey,
    ...(owner.legacy ? { legacy: true } : {}),
    profile: owner.profile.trim(),
    ...(owner.routeExplicit ? { routeExplicit: true } : {}),
    ...(owner.targetProfile?.trim() ? { targetProfile: owner.targetProfile.trim() } : {})
  }

  writeFreshDraftOwnerEntry(payload)
}

export function rekeyFreshDraftOwner(
  previousKey: string,
  nextKey: string,
  legacyKey = 'hermes:composer-drafts:v3'
): void {
  if (
    typeof window === 'undefined' ||
    !previousKey ||
    !nextKey ||
    previousKey === nextKey ||
    isProfilePinnedWindow()
  ) {
    return
  }

  try {
    const existing = readFreshDraftOwnerEntry(previousKey)

    if (!existing) {
      return
    }

    // Preserve previousKey's owner whenever unsent draft text still exists for
    // it in the shared stash: another window may still hold previousKey in its
    // own sessionStorage while this window rotates to a fresh key.
    const stash = hasDraftStash() ? readDraftStash() : readLegacyDrafts(legacyKey)
    const previousDraft = stash.get(previousKey)

    if (!previousDraft || typeof previousDraft.text !== 'string' || !previousDraft.text) {
      removeFreshDraftOwnerEntry(previousKey)
    }

    writeFreshDraftOwnerEntry({ ...existing, draftKey: nextKey }, legacyKey)
  } catch {
    // Ignore unreadable storage.
  }
}

/** `text: null` marks a draft cleared at `at` (sent, emptied). */
export interface StashEntry {
  at: number
  text: string | null
}

export type StashEntries = Map<string, StashEntry>

interface StoredStash {
  cleared?: Record<string, number>
  drafts?: Record<string, { at?: number; text?: string }>
  /** `false`: the legacy list could not be written with this stash, so it is not a copy of it. */
  mirrored?: boolean
}

// A marker only has to outlive another window's stale copy (milliseconds);
// the cap bounds a long session's sends.
const CLEARED_MARKER_TTL_MS = 10 * 60_000
const MAX_CLEARED_MARKERS = 200
const MIRROR_RECEIPT_PREFIX = 'hermes:composer-drafts:v3-mirror:'
const MAX_MIRROR_RECEIPTS = 32

/** a wins over b: saved later, or (same millisecond) by a fixed order so every window agrees. */
export function newerEntry(a: StashEntry | undefined, b: StashEntry | undefined): boolean {
  if (!a) {
    return false
  }

  if (!b || a.at !== b.at) {
    return !b || a.at > b.at
  }

  return (a.text ?? '') > (b.text ?? '')
}

export function hasDraftStash(): boolean {
  try {
    return window.localStorage.getItem(DRAFT_STASH_STORAGE_KEY) !== null
  } catch {
    return false
  }
}

/** Later than every entry in `entries` and no earlier than the wall clock. */
export function nextStashStamp(entries: StashEntries, now: number): number {
  let highest = 0

  for (const entry of entries.values()) {
    highest = Math.max(highest, entry.at)
  }

  return Math.max(now, highest + 1)
}

function readStoredStash(): StoredStash {
  try {
    return JSON.parse(window.localStorage.getItem(DRAFT_STASH_STORAGE_KEY) ?? '{}') as StoredStash
  } catch {
    return {}
  }
}

export function readDraftStash(): StashEntries {
  const entries: StashEntries = new Map()

  try {
    const stored = readStoredStash()

    for (const [key, at] of Object.entries(stored.cleared ?? {})) {
      entries.set(key, { at: Number(at) || 0, text: null })
    }

    for (const [key, draft] of Object.entries(stored.drafts ?? {})) {
      if (typeof draft?.text === 'string' && draft.text) {
        entries.set(key, { at: Number(draft.at) || 0, text: draft.text })
      }
    }
  } catch {
    // Unreadable reads as empty: every window then writes back what it saved.
  }

  return entries
}

function hashText(text: string): string {
  let a = 0x811c9dc5
  let b = 0x9e3779b9

  for (let index = 0; index < text.length; index++) {
    const code = text.charCodeAt(index)
    a = Math.imul(a ^ code, 0x01000193)
    b = Math.imul(b ^ code, 0x5bd1e995)
  }

  return `${(a >>> 0).toString(36)}${(b >>> 0).toString(36)}`
}

const mirrorReceiptKey = (raw: string | null) => MIRROR_RECEIPT_PREFIX + hashText(raw ?? '')

function readLegacyRaw(legacyKey: string): string | null | undefined {
  try {
    return window.localStorage.getItem(legacyKey)
  } catch {
    return undefined
  }
}

/** Record that this build is about to write `raw` as the list; drop receipts past the marker lifetime or the cap. */
function writeMirrorReceipt(raw: string | null, now: number): void {
  const storage = window.localStorage

  const receipts = Array.from({ length: storage.length }, (_, index) => storage.key(index))
    .filter((key): key is string => key?.startsWith(MIRROR_RECEIPT_PREFIX) ?? false)
    .map(key => [key, Number(storage.getItem(key))] as const)
    .sort(([, a], [, b]) => b - a)

  receipts.forEach(([key, at], index) => {
    if (index >= MAX_MIRROR_RECEIPTS - 1 || !(now - at < CLEARED_MARKER_TTL_MS)) {
      storage.removeItem(key)
    }
  })
  storage.setItem(mirrorReceiptKey(raw), String(now))
}

/** The list as it stands is one this build wrote recently (an unfinished mirror), not an older build's. */
function isOwnMirror(raw: string | null, now: number): boolean {
  try {
    return now - Number(window.localStorage.getItem(mirrorReceiptKey(raw)) ?? -Infinity) < CLEARED_MARKER_TTL_MS
  } catch {
    return false
  }
}

/** The pre-v4 list (absent reads as empty); `null` when it is unreadable. */
function parseLegacyDrafts(legacyKey: string): StashEntries | null {
  try {
    const raw = window.localStorage.getItem(legacyKey)
    const texts: unknown = raw ? JSON.parse(raw) : {}

    if (!texts || typeof texts !== 'object' || Array.isArray(texts)) {
      return null
    }

    return new Map(
      Object.entries(texts)
        .filter((entry): entry is [string, string] => typeof entry[1] === 'string' && entry[1] !== '')
        .map(([key, text]) => [key, { at: 0, text }])
    )
  } catch {
    return null
  }
}

/** The pre-v4 list: texts with no times, so every one counts as the oldest. */
export function readLegacyDrafts(legacyKey: string): StashEntries {
  return parseLegacyDrafts(legacyKey) ?? new Map()
}

/**
 * Keys whose text in the legacy list is not the stash's (a cleared marker reads
 * as absent); `null` when the list is unreadable, which proves nothing.
 */
function legacyChanges(entries: StashEntries, legacyKey: string): Map<string, string | null> | null {
  const legacy = parseLegacyDrafts(legacyKey)

  if (!legacy) {
    return null
  }

  const changes = new Map<string, string | null>()

  for (const key of new Set([...entries.keys(), ...legacy.keys()])) {
    const theirs = legacy.get(key)?.text ?? null

    if (theirs !== (entries.get(key)?.text ?? null)) {
      changes.set(key, theirs)
    }
  }

  return changes
}

/**
 * Take what an older build changed in the legacy list since this build last
 * wrote it: edited and added drafts, and keys it dropped (sent or cleared
 * there) as cleared markers, all stamped newest. `null` when nothing changed.
 */
export function adoptLegacyEdits(entries: StashEntries, legacyKey: string, now: number): StashEntries | null {
  const raw = readLegacyRaw(legacyKey)

  if (readStoredStash().mirrored === false || raw === undefined || isOwnMirror(raw, now)) {
    return null
  }

  const changes = legacyChanges(entries, legacyKey)

  if (!changes?.size) {
    return null
  }

  const at = nextStashStamp(entries, now)
  const adopted: StashEntries = new Map(entries)

  for (const [key, text] of changes) {
    adopted.set(key, { at, text })
  }

  return adopted
}

/** Rewrite the legacy list from the stored stash when another window's write left it behind. */
export function healLegacyMirror(legacyKey: string): void {
  const entries = readDraftStash()

  if (legacyChanges(entries, legacyKey)?.size !== 0) {
    writeLegacyList(entries, legacyKey)
  }
}

/** Keep the `maxDrafts` most recently saved drafts and only recent cleared markers. */
export function compactDraftStash(entries: StashEntries, maxDrafts: number, now: number): StashEntries {
  const byRecency = [...entries].sort(([ka, a], [kb, b]) => b.at - a.at || (ka < kb ? -1 : ka > kb ? 1 : 0))
  const kept: StashEntries = new Map()
  let drafts = 0
  let markers = 0

  for (const [key, entry] of byRecency) {
    if (entry.text !== null) {
      if (drafts++ < maxDrafts) {
        kept.set(key, entry)
      }
    } else if (now - entry.at < CLEARED_MARKER_TTL_MS && markers++ < MAX_CLEARED_MARKERS) {
      kept.set(key, entry)
    }
  }

  return kept
}

/** The legacy `{ key: text }` list, oldest first (its most-recent-last order); `false` when storage refused. */
function writeLegacyList(entries: StashEntries, legacyKey: string): boolean {
  const texts: Record<string, string> = {}

  for (const [key, entry] of [...entries].sort(([, a], [, b]) => a.at - b.at)) {
    if (entry.text !== null) {
      texts[key] = entry.text
    }
  }

  const raw = Object.keys(texts).length === 0 ? null : JSON.stringify(texts)

  try {
    writeMirrorReceipt(raw, Date.now())

    if (raw === null) {
      window.localStorage.removeItem(legacyKey)
    } else {
      window.localStorage.setItem(legacyKey, raw)
    }

    return true
  } catch {
    return false
  }
}

/**
 * Write the legacy list, then the stash; `false` when storage refused the stash.
 * The list goes first so a stash write that fails leaves the list newer, and
 * the next boot adopts it (its receipt is dropped so it reads as unmirrored); a
 * list write that fails marks the stash `mirrored: false`, so the next boot
 * does not take the stale list for an older build's.
 */
export function writeDraftStash(entries: StashEntries, legacyKey: string): boolean {
  const drafts: NonNullable<StoredStash['drafts']> = {}
  const cleared: Record<string, number> = {}

  for (const [key, entry] of [...entries].sort(([, a], [, b]) => a.at - b.at)) {
    if (entry.text === null) {
      cleared[key] = entry.at
    } else {
      drafts[key] = { at: entry.at, text: entry.text }
    }
  }

  const mirrored = writeLegacyList(entries, legacyKey)

  try {
    const raw = JSON.stringify(mirrored ? { cleared, drafts } : { cleared, drafts, mirrored })

    if (window.localStorage.getItem(DRAFT_STASH_STORAGE_KEY) !== raw) {
      window.localStorage.setItem(DRAFT_STASH_STORAGE_KEY, raw)
    }

    return true
  } catch {
    try {
      window.localStorage.removeItem(mirrorReceiptKey(window.localStorage.getItem(legacyKey)))
    } catch {
      // Storage refused everything: the next boot reads what is left.
    }

    return false
  }
}
