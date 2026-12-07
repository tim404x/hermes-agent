/**
 * The two roster actions that reach outside a component: the unread/toast
 * poll every roster refresh feeds, and the click path that fronts one exact
 * bot's canonical chat.
 *
 * They sit beside the surfaces rather than inside them — the bot row, the
 * roster pane and the plugin's own lifecycle all invoke them, and none of
 * them can own an action the others call without importing a sibling surface.
 */

import { ackStoredSessionId, atom, haptic, host, markSessionUnreadFinished } from '@hermes/plugin-sdk'

import {
  $openBotChat,
  $pendingBotOpen,
  $selectedBot,
  lastToastedPreview,
  rosterWatermarks,
  saveSelectedRosterBot
} from './bot-state'
import {
  isStaleBotChatTile,
  notifyBotOpenFailure,
  openBotCanonicalChat,
  openConfirmedCanonicalChat,
  paintCachedCanonicalChat,
  prepareBotSource,
  resolveCanonicalChatAfterPaint
} from './canonical-chat'
import type { BotChatOpenIntent, BotOpenFailurePhase } from './canonical-chat'
import {
  $botMeta,
  $lastRoster,
  botActivitySession,
  botRosterKey,
  botSelectionKey,
  hasFreshRosterCanonicalHint,
  ROSTER_SNAPSHOT_FRESH_MAX_AGE_MS,
  rosterSnapshotAgeMs
} from './data'
import { $groupChats, $groupChatWorkspace } from './group-chat'
import { openGroupChat } from './group-chat-view'
import { liveGroupChatNames } from './group-membership'
import { closeGroupChatMainTab, groupOpenOrigin } from './group-panes'
import { displayName } from './labels'
import {
  botRosterMeta,
  botWorkspaceOwnerKey,
  resolveBotConnectionRoute,
  setBotsWorkspaceOwner
} from './routing'
import { botCanonicalSessionId } from './row-helpers'
import { bumpBotOpenGeneration, getBotOpenGeneration, getPluginCtx } from './shared'
import type { RosterRow } from './types'

// last_active watermark per source-qualified bot, seeded on first poll so a
// fresh mount doesn't mark ancient history unread.
let watermarksSeeded = false

/** User pref: toast on every new bot activity. Default OFF — a busy roster
 *  (cron runs, bot-to-bot chatter) turns the toasts into a firehose, and the
 *  unread badge already carries the signal. Persisted via ctx.storage. */
export const $activityToasts = atom(false)

/** Flip the activity-toast pref and persist it. */
export function setActivityToasts(enabled: boolean) {
  $activityToasts.set(enabled)

  try {
    Promise.resolve(getPluginCtx()?.storage?.set?.('activity-toasts', enabled)).catch(() => undefined)
  } catch {
    /* storage unavailable — pref holds for this window only */
  }
}

/** Profile bucket used by core's unread store and Portal's hidden-agent attention:
 *  remote aliases resolve to their backend `targetProfile` when present. */
function botUnreadProfile(bot: RosterRow): string {
  return bot.route?.targetProfile || bot.targetProfile || bot.name
}

/** Retire every distinct canonical session id under the bot's owning profile. */
function ackBotCanonicalIds(bot: RosterRow, ids: readonly (null | string | undefined)[]) {
  const profile = botUnreadProfile(bot)
  const seen = new Set<string>()

  for (const id of ids) {
    if (id && !seen.has(id)) {
      seen.add(id)
      ackStoredSessionId(id, profile)
    }
  }
}

/** True when the session whose activity moved is already focused on screen
 *  under the same owning connection and profile (fails closed when the
 *  focused owner is absent or ambiguous). */
function isActivitySessionFocused(bot: RosterRow, activity: ReturnType<typeof botActivitySession>): boolean {
  const focused = String(host.state.focusedStoredSessionId?.get?.() || '')

  if (!focused || !activity) {
    return false
  }

  const idMatches =
    activity.id === focused ||
    ('resolved_id' in activity && Boolean(activity.resolved_id) && activity.resolved_id === focused)

  if (!idMatches) {
    return false
  }

  const focusedOwner = host.state.focusedSessionOwner?.get?.()
  const ownerProfile = String(focusedOwner?.profile || '').trim()
  const ownerConnectionId = String(focusedOwner?.connectionId || '').trim()

  if (!ownerProfile || !ownerConnectionId) {
    return false
  }

  const activeConnectionId = String(host.state.connectionId?.get?.() || 'local').trim() || 'local'
  const botConnectionId = String(
    bot.route?.connectionId || bot.connectionId || (bot.remoteSource ? '' : activeConnectionId)
  ).trim()

  if (!botConnectionId || ownerConnectionId !== botConnectionId) {
    return false
  }

  return ownerProfile === botUnreadProfile(bot) || ownerProfile === bot.name
}

/** Session id for the exact conversation returned by `botActivitySession`:
 *  uses the lineage tip (`resolved_id`) when present, else `id`, and returns
 *  `null` when the advancing row carries no usable id (older gateway) rather
 *  than misattributing activity to an unchanged sibling chat. */
function activitySessionId(activity: ReturnType<typeof botActivitySession>): null | string {
  if (!activity) {
    return null
  }

  return ('resolved_id' in activity && activity.resolved_id) || activity.id || null
}

/** Whether the advancing activity belongs to the conversation already focused
 *  on screen. Modern hosts require an owner-qualified session match so a side
 *  chat or another profile's colliding id never suppresses unread or triggers
 *  a background refresh; legacy hosts without `focusedStoredSessionId` fall
 *  back to `$selectedBot`. */
function isActivityOnScreen(
  bot: RosterRow,
  key: string,
  activity: ReturnType<typeof botActivitySession>,
  isCanonicalActivity: boolean
): boolean {
  return host.state.focusedStoredSessionId
    ? isActivitySessionFocused(bot, activity)
    : isCanonicalActivity && $selectedBot.get() === key
}

/** Detect new inbound activity from a fresh roster: last_active moved past
 *  the watermark for a bot whose chat isn't on screen -> unread + toast.
 *  Watermarks follow botActivitySession (canonical Bot Chat included) —
 *  last_session alone never sees the hidden Bot Chat, so DMs delivered
 *  there would neither badge nor toast. The MARK, though, goes on whichever of
 *  the two actually moved: a dot on the canonical Bot Chat means that chat has
 *  something new, never that some other session of the same bot did.
 *
 *  This poll is the ONLY unread signal a canonical Bot Chat can have: it is
 *  unconditionally hidden, so it never reaches the session list the backend's
 *  own unread watermark iterates, and deliveries from the CLI, cron, another
 *  bot, or another machine never touch this window's live turn edge either. */
export function trackInboundActivity(roster: RosterRow[]) {
  const seeding = !watermarksSeeded
  watermarksSeeded = true

  for (const bot of roster) {
    const key = botSelectionKey(bot)
    const activity = botActivitySession(bot)
    const ts = activity?.last_active || 0
    const prev = rosterWatermarks.get(key) || 0
    rosterWatermarks.set(key, Math.max(prev, ts))

    if (seeding || ts <= prev) {
      // Seed (or refresh) the last-toasted preview so a fresh mount, or a row
      // whose activity hasn't advanced, treats current content as already-seen
      // rather than replaying it — or a busy bridge's unchanged preview — as a
      // duplicate toast.
      lastToastedPreview.set(key, (activity?.preview || '').trim())

      continue
    }

    const isCanonicalActivity = Boolean(bot.canonical_session) && activity === bot.canonical_session

    // Activity in the exact conversation on screen is already visible —
    // refresh the focused canonical Bot Chat in place and skip unread marking.
    // On modern hosts this requires an owner-qualified match so a colliding id
    // with a conflicting or ambiguous (null) focusedSessionOwner neither
    // suppresses unread nor refreshes the wrong profile into main.
    if (isActivityOnScreen(bot, key, activity, isCanonicalActivity)) {
      if (isCanonicalActivity) {
        refreshOpenBotChat(bot)
      }

      continue
    }

    // IDENTITY — the marker goes on the conversation whose activity moved.
    // `botActivitySession` answers with the FRESHER of the canonical Bot Chat
    // and the profile's newest visible session, while the roster row's dot
    // reads the canonical id (`botCanonicalSessionId`). Writing that canonical
    // marker for an advance in another session claims unread content the Bot
    // Chat does not have, and opening the Bot Chat then clears a dot for
    // content the user never read. The session that moved carries its own row
    // and its own marker.
    const advancedSessionId = activitySessionId(activity)

    if (advancedSessionId) {
      // Straight into core's unread store, keyed by the same id the matching
      // row's SessionStatusDot reads — a parallel map here would be a second
      // badge that drifts from the dot.
      markSessionUnreadFinished(advancedSessionId, botUnreadProfile(bot))
    }

    // Roster-hidden bots stay quiet: the mark above accumulates silently
    // (unhiding reveals the dot) but a hidden bot never toasts.
    if (botRosterMeta(bot, $botMeta.get())?.hidden) {
      continue
    }

    // Toasts are opt-in: the unread mark is recorded above regardless, but the
    // per-message notification fires only when the user enabled it.
    const preview = (activity?.preview || '').trim()

    // Content-level dedup, tracked independently of the toast pref so the
    // memory stays accurate whether or not toasts are on: skip re-surfacing an
    // identical preview a busy bridge keeps re-pinging (last_active advances
    // but the visible content is unchanged). Unread marking above is unaffected.
    if (lastToastedPreview.get(key) === preview) {
      continue
    }

    lastToastedPreview.set(key, preview)

    if ($activityToasts.get()) {
      const meta = botRosterMeta(bot, $botMeta.get())
      const label = displayName(bot, meta)
      const inbound = /^Message from/i.test(preview)
      host.notify({
        kind: 'info',
        title: inbound ? `\uD83E\uDD16 New message for ${label}` : `${label} has new activity`,
        message: preview.slice(0, 140) || 'Open the chat to see it.'
      })
    }
  }
}

/** The open Bot Chat's canonical session moved on the gateway (a cron
 *  `bot-chat:` delivery, a teammate's `message_agent`, a group round, a CLI
 *  turn) — none of those arrive on this window's live stream, so the pane
 *  kept painting a stale transcript until an app restart (#99393). Re-run the
 *  same registry open the row click uses: it fronts the chat in place and
 *  forceResume re-pulls the transcript. Only while that chat is the FOCUSED
 *  session — a group room or another tab owning the center must not be
 *  yanked away by background activity — and never mid-turn, when the
 *  activity is the turn itself, already streaming.
 *
 *  BACKGROUND wake: passed through as `background` so the refresh runs
 *  refreshInPlace and never navigates — this fires on roster activity,
 *  not a user gesture, so whatever route is showing stays showing (issue
 *  121874). */
interface RefreshOpenBotChatOptions {
  allowWhileBusy?: boolean
  /** Present only for a user click that fronted an already-open tab: if the
   *  background revalidation discovers compression advanced the lineage tip
   *  (so the focused tile was stale and discarded), navigate the still-
   *  current click to the replacement tip and update `$openBotChat`. */
  clickContext?: {
    correlationId: string
    fronted: { registryId: string; storedSessionId: string }
    generation: number
    intent: BotChatOpenIntent
    key: string
    label?: string
    meta: ReturnType<typeof botRosterMeta>
    startedAt: number
  }
}

function confirmationScopeForBot(bot: RosterRow, generation: number) {
  const resolution = resolveBotConnectionRoute(bot)
  const route = resolution.route
  const rawConn = host.state.connectionId?.get?.()
  const activeConn =
    (typeof rawConn === 'string' && rawConn.trim()) ||
    (typeof host.activeConnectionId === 'function' ? String(host.activeConnectionId() || '').trim() : '') ||
    'local'

  const connectionId = (route?.connectionId || bot.connectionId || activeConn).trim()
  const targetProfile = (route?.targetProfile || bot.name || 'default').trim() || 'default'

  return {
    connectionId,
    generation,
    profile: (bot.name || targetProfile).trim() || 'default',
    targetProfile
  }
}

interface BotOpenNavigationGuard {
  allowSessionId: (id: null | string | undefined) => void
  dispose: () => void
  isCurrent: () => boolean
}

const RESERVED_HASH_ROUTES = new Set([
  '/',
  '/session-import',
  '/settings',
  '/command-center',
  '/connections',
  '/capabilities',
  '/messaging',
  '/webhooks',
  '/artifacts',
  '/cron',
  '/inbox',
  '/profiles',
  '/agents',
  '/starmap',
  '/design-system'
])

function decodeHashSessionSegment(raw: string): string | null {
  try {
    const decoded = decodeURIComponent(raw).trim()

    return decoded || null
  } catch {
    return raw.trim() || null
  }
}

/** Recognize BOTH canonical `#/<id>` (per `src/app/routes.ts` `SESSION_ROUTE_PREFIX = '/'`)
 *  and legacy `#/session/<id>` hash routes so the navigation guard never
 *  mistakes a normal bot switch's own route commit for supersession. */
function hashRouteSessionId(hash: string): string | null {
  if (!hash.startsWith('#/')) {
    return null
  }

  const rawPath = hash.slice(1)
  const cut = rawPath.search(/[?#]/)
  const pathname = cut === -1 ? rawPath : rawPath.slice(0, cut)

  const legacyMatch = /^\/session\/([^/]+)$/.exec(pathname)

  if (legacyMatch) {
    return decodeHashSessionSegment(legacyMatch[1])
  }

  if (RESERVED_HASH_ROUTES.has(pathname)) {
    return null
  }

  const canonicalMatch = /^\/([^/]+)$/.exec(pathname)

  return canonicalMatch ? decodeHashSessionSegment(canonicalMatch[1]) : null
}

/** Track BOTH bot-open generation AND shell navigation/focus intent (e.g. the
 *  user clicking a side chat, switching routes, or opening a group chat) so a
 *  late-settling Bot A validation NEVER steals focus, acks unread, or reclaims
 *  `$openBotChat` after the user moved elsewhere. */
function createBotOpenNavigationGuard(
  generation: number,
  initialAllowedIds: readonly (null | string | undefined)[]
): BotOpenNavigationGuard {
  const allowedIds = new Set<string>(
    initialAllowedIds.filter((id): id is string => typeof id === 'string' && id.trim().length > 0).map(id => id.trim())
  )
  const initialFocused = String(host.state.focusedStoredSessionId?.get?.() ?? '').trim()
  const initialHash = typeof window !== 'undefined' ? window.location.hash : ''
  let sawTargetFocus = Boolean(initialFocused && allowedIds.has(initialFocused))
  let navigatedAway = false

  const unsubFocus = host.state.focusedStoredSessionId?.listen?.(next => {
    const clean = String(next ?? '').trim()

    if (!clean) {
      return
    }

    if (allowedIds.has(clean)) {
      sawTargetFocus = true
    } else {
      navigatedAway = true
    }
  })

  const onHashChange = () => {
    if (typeof window === 'undefined') {
      return
    }

    const nextHash = window.location.hash

    if (!nextHash || (!sawTargetFocus && nextHash === initialHash)) {
      return
    }

    const target = hashRouteSessionId(nextHash)

    if (target && allowedIds.has(target)) {
      sawTargetFocus = true
    } else {
      navigatedAway = true
    }
  }

  if (typeof window !== 'undefined' && typeof window.addEventListener === 'function') {
    window.addEventListener('hashchange', onHashChange)
  }

  const isCurrent = (): boolean => {
    if (generation !== getBotOpenGeneration() || navigatedAway || $groupChatWorkspace.get()) {
      return false
    }

    const currentFocused = String(host.state.focusedStoredSessionId?.get?.() ?? '').trim()

    if (currentFocused && !allowedIds.has(currentFocused) && (sawTargetFocus || currentFocused !== initialFocused)) {
      return false
    }

    if (typeof window !== 'undefined') {
      const currentHash = window.location.hash

      if (currentHash && currentHash !== initialHash) {
        const hashTarget = hashRouteSessionId(currentHash)

        if (!hashTarget || !allowedIds.has(hashTarget)) {
          return false
        }
      }
    }

    return true
  }

  return {
    allowSessionId: id => {
      if (typeof id === 'string' && id.trim()) {
        allowedIds.add(id.trim())
      }
    },
    dispose: () => {
      unsubFocus?.()

      if (typeof window !== 'undefined' && typeof window.removeEventListener === 'function') {
        window.removeEventListener('hashchange', onHashChange)
      }
    },
    isCurrent
  }
}

function scheduleCommittedPaintMark(correlationId: string, sessionId: string, isCurrent: () => boolean): void {
  const stamp = () => {
    if (isCurrent()) {
      host.recordPerfMark?.(correlationId, 'paint', { sessionId })
    }
  }

  if (typeof requestAnimationFrame === 'function') {
    requestAnimationFrame(stamp)
  } else {
    stamp()
  }
}

function ackBotChatUnread(
  bot: RosterRow,
  openedSessionId?: null | string,
  registryId?: null | string
): void {
  // The persisted half of clear-on-open. The transient dot is retired by
  // core's own selection path once the chat lands; this retires every known
  // canonical identity under the bot's owning profile once open/focus succeeds.
  const ids = [
    registryId,
    openedSessionId,
    botCanonicalSessionId(bot),
    bot.canonical_session?.id,
    bot.canonical_session?.resolved_id
  ]
  ackBotCanonicalIds(bot, ids)

  const scope = confirmationScopeForBot(bot, getBotOpenGeneration())
  const ownerScope = {
    connectionId: scope.connectionId,
    profile: scope.targetProfile || scope.profile
  }
  const seen = new Set<string>()

  for (const id of ids) {
    if (id && !seen.has(id)) {
      seen.add(id)
      host.markSessionReadConfirmed?.(id, ownerScope)
    }
  }
}

function refreshOpenBotChat(bot: RosterRow, { allowWhileBusy = false, clickContext }: RefreshOpenBotChatOptions = {}) {
  const canonicalIds = [bot.canonical_session?.id, bot.canonical_session?.resolved_id].filter(Boolean).map(String)
  const focused = String(host.state.focusedStoredSessionId?.get?.() || '')

  if (!focused || !canonicalIds.includes(focused) || (!allowWhileBusy && host.state.busy.get())) {
    return
  }

  const generation = clickContext?.generation ?? getBotOpenGeneration()
  const guard = createBotOpenNavigationGuard(generation, canonicalIds)
  const openingStillCurrent = guard.isCurrent

  void openBotCanonicalChat(bot, {
    allowSessionId: guard.allowSessionId,
    background: true,
    openingStillCurrent
  })
    .then(async refreshed => {
      if (!refreshed || !clickContext) {
        return
      }

      const holdScope = confirmationScopeForBot(bot, generation)

      if (refreshed.openedId === clickContext.fronted.storedSessionId) {
        if (!openingStillCurrent()) {
          return
        }

        host.clearSessionOpenConfirmation?.(refreshed.openedId, holdScope)

        if (refreshed.registryId !== clickContext.fronted.registryId) {
          $openBotChat.set({
            key: clickContext.key,
            openedRegistryId: refreshed.registryId,
            openedSessionId: refreshed.openedId
          })
        }

        return
      }

      // Compression advanced the lineage tip after the last roster poll:
      // `openBotCanonicalChat(background: true)` already verified
      // `openingStillCurrent()` right before discarding the stale focused tile
      // (discarding that tile causes the pane shell to fall back focus to an
      // adjacent tab — NOT a user click). Verify generation/group state and
      // navigate the still-current click to the replacement tip.
      if (generation !== getBotOpenGeneration() || $groupChatWorkspace.get()) {
        return
      }

      host.clearSessionOpenConfirmation?.(refreshed.openedId, holdScope)
      guard.dispose()
      const replaceGuard = createBotOpenNavigationGuard(generation, [
        ...canonicalIds,
        refreshed.openedId,
        refreshed.registryId
      ])

      try {
        const navigated = await openBotCanonicalChat(bot, {
          allowSessionId: replaceGuard.allowSessionId,
          intent: clickContext.intent,
          openingStillCurrent: replaceGuard.isCurrent
        })

        if (!navigated || !replaceGuard.isCurrent()) {
          return
        }

        host.clearSessionOpenConfirmation?.(navigated.openedId, holdScope)
        host.bindPerfTraceSession?.(clickContext.correlationId, navigated.openedId, null)
        $openBotChat.set({
          key: clickContext.key,
          openedRegistryId: navigated.registryId,
          openedSessionId: navigated.openedId
        })
        ackBotChatUnread(bot, navigated.openedId)
      } catch (error) {
        if (replaceGuard.isCurrent()) {
          if ($openBotChat.get()?.key === clickContext.key) {
            $openBotChat.set(null)
          }

          logBotOpenFailure(
            clickContext.correlationId,
            readBotOpenFailurePhase(error, 'open_session'),
            clickContext.key,
            clickContext.startedAt,
            error
          )
          notifyBotOpenFailure(error, bot, 'open', {
            botName: clickContext.label || displayName(bot, clickContext.meta),
            explain: Boolean(clickContext.label)
          })
        }
      } finally {
        replaceGuard.dispose()
      }
    })
    .catch(() => {
      /* the next click or reclaim event re-resolves it */
    })
    .finally(() => {
      guard.dispose()
    })
}

/** Release the pending-open mark, but only for the flight that set it: a
 *  superseded flight settling late must not clear its successor's mark. */
function settlePendingBotOpen(generation: number) {
  if ($pendingBotOpen.get()?.generation === generation) {
    $pendingBotOpen.set(null)
  }
}

/** Front the bot's canonical Bot Chat when it is ALREADY open as a tab —
 *  presentation only, no registry round-trip. Returns the fronted stored id,
 *  or null when the chat is not on screen (or this shell cannot tell) and the
 *  caller must resolve the registry.
 *
 *  Only the canonical chat qualifies: a tile whose stored id is the roster's
 *  server-resolved `canonical_session` (registry row or its lineage tip). An
 *  earlier version fronted whatever bots-workspace tab the user last had
 *  active — a `+` side thread persisted in Local Storage across restarts and
 *  won every click forever while the row kept previewing the Bot Chat, so
 *  sidebar and center described two different conversations ("[Bots] -
 *  Sessions is not in sync again"). Side tabs stay open; they never answer a
 *  click aimed at the bot. Canonical-titled tiles at a foreign id are stale
 *  (hermes-agent#90102) and are discarded. Without `canonical_session` (older
 *  gateway) nothing can be verified, so nothing is fronted. */
function focusExistingBotTab(bot: RosterRow): null | { registryId: string; storedSessionId: string } {
  if (typeof host.focusOpenWorkspaceSession !== 'function') {
    return null
  }

  const canonical = bot?.canonical_session
  const canonicalIds = [canonical?.id, canonical?.resolved_id].filter(Boolean).map(String)

  if (canonicalIds.length === 0) {
    return null
  }

  try {
    const focused = host.focusOpenWorkspaceSession(
      botWorkspaceOwnerKey(bot),
      isStaleBotChatTile(canonicalIds),
      canonicalIds
    )

    return typeof focused === 'string' && focused
      ? { registryId: String(canonical!.id), storedSessionId: focused }
      : null
  } catch {
    return null
  }
}

/** Select one exact roster owner and open its canonical Bot Chat — the same
 *  session the row previews. Resolution always goes through the owner
 *  profile's "Bot Chat" title registry: an already-open canonical tab is
 *  fronted (focusExistingBotTab), otherwise openBotCanonicalChat resolves and
 *  opens it in place; side tabs the user opened with `+` stay open beside it. A click never fronts a side tab: an
 *  earlier "return to the last open tab" shortcut left the center on a `+`
 *  thread (persisted in Local Storage across restarts) while the row kept
 *  previewing the Bot Chat — sidebar and center described two different
 *  conversations ("[Bots] - Sessions is not in sync again"). The workspace
 *  remembers only this transient opened-view observation; it never stores or
 *  resolves a canonical-chat id. */
export interface OpenRosterBotOptions {
  /** `tab`: open the Bot Chat as a stacked tab beside the current chat
   *  (⌘/⌃-click, "Open in new tab") instead of loading it into main. An
   *  already-open Bot Chat is fronted either way. */
  intent?: BotChatOpenIntent
  /** The name the clicked row shows (the redesign's agent rows read the profile name). A failure
   *  toast names the agent with it and says why in its body, so it never names another agent. */
  label?: string
}

const BOT_OPEN_PHASE_SYMBOL = Symbol.for('hermes.botOpenFailurePhase')

function monotonicNowMs(): number {
  return typeof performance !== 'undefined' && typeof performance.now === 'function' ? performance.now() : Date.now()
}

let botOpenCorrelationSeq = 0

function createBotOpenCorrelationId(generation: number): string {
  botOpenCorrelationSeq += 1

  return `bot-open-${generation}-${Date.now().toString(36)}-${botOpenCorrelationSeq}`
}

function readBotOpenFailurePhase(error: unknown, fallback: BotOpenFailurePhase): BotOpenFailurePhase {
  if (error && typeof error === 'object') {
    const tagged = (error as Record<symbol, unknown>)[BOT_OPEN_PHASE_SYMBOL]

    if (tagged === 'prepare_source' || tagged === 'list_canonical' || tagged === 'open_session') {
      return tagged
    }
  }

  return fallback
}

const MAX_DIAGNOSTIC_BOT_KEY_CHARS = 120
const MAX_DIAGNOSTIC_CORRELATION_ID_CHARS = 80
const MAX_DIAGNOSTIC_ERROR_CHARS = 300

function sanitizeDiagnosticField(raw: unknown, maxChars: number): string {
  const singleLine = String(raw ?? '')
    .replace(/[\r\n\t]+/g, ' ')
    .replace(/\s{2,}/g, ' ')
    .trim()

  const redacted = singleLine
    .replace(/\b(Bearer|Basic)\s+[A-Za-z0-9._~+/=-]+/gi, '$1 [redacted]')
    .replace(/(\b(?:https?|wss?):\/\/)([^/\s:@]+):([^/\s@]+)@/gi, '$1[redacted]@')
    .replace(
      /([?&;,\s]|^)(token|api[_-]?key|secret|password|passwd|authorization|session[_-]?token|cookie|x-hermes-session-token)(\s*[:=]\s*)(?!\[redacted\]|(?:Bearer|Basic)\b)([^\s&;,)'"]+)/gi,
      '$1$2$3[redacted]'
    )
    .replace(
      /\b(?:sk-[A-Za-z0-9_-]{12,}|gh[po]_[A-Za-z0-9]{16,}|github_pat_[A-Za-z0-9_]{16,}|xox[baprs]-[A-Za-z0-9-]{10,}|AIza[0-9A-Za-z_-]{20,}|AKIA[0-9A-Z]{16})\b/g,
      '[redacted]'
    )

  if (redacted.length <= maxChars) {
    return redacted
  }

  return `${redacted.slice(0, Math.max(0, maxChars - 1))}\u2026`
}

function logBotOpenFailure(
  correlationId: string,
  phase: BotOpenFailurePhase,
  botKey: string,
  startedAt: number,
  error: unknown
): void {
  const elapsedMs = Math.max(0, Math.round(monotonicNowMs() - startedAt))
  const errorText = error instanceof Error ? error.message : String(error || 'Unknown error')
  const details = {
    botKey: sanitizeDiagnosticField(botKey, MAX_DIAGNOSTIC_BOT_KEY_CHARS),
    correlationId: sanitizeDiagnosticField(correlationId, MAX_DIAGNOSTIC_CORRELATION_ID_CHARS),
    elapsedMs,
    error: sanitizeDiagnosticField(errorText, MAX_DIAGNOSTIC_ERROR_CHARS),
    phase
  }

  // Electron's console-message bridge flattens non-string arguments to
  // "[object Object]", so serialize the bounded, redacted fields directly
  // into the log message string.
  console.error(`[hermes-bots] bot open failed ${JSON.stringify(details)}`)
}

function matchesExactRosterOwnerForOpen(base: RosterRow, row: RosterRow): boolean {
  const baseConnectionId = (base.connectionId ?? '').trim()
  const baseRouteConnectionId = (base.route?.connectionId ?? '').trim()

  if (baseConnectionId && baseRouteConnectionId && baseConnectionId !== baseRouteConnectionId) {
    return false
  }

  const baseTargetProfile = (base.targetProfile ?? '').trim()
  const baseRouteTargetProfile = (base.route?.targetProfile ?? '').trim()

  if (baseTargetProfile && baseRouteTargetProfile && baseTargetProfile !== baseRouteTargetProfile) {
    return false
  }

  const expectedConnectionId = baseRouteConnectionId || baseConnectionId
  const rowConnectionId = (row.connectionId ?? '').trim()
  const routeConnectionId = (row.route?.connectionId ?? '').trim()

  if (rowConnectionId && routeConnectionId && rowConnectionId !== routeConnectionId) {
    return false
  }

  const expectedTargetProfile = baseRouteTargetProfile || baseTargetProfile || (base.name ?? '').trim()

  if (!expectedTargetProfile) {
    return false
  }

  const rowTargetProfile = (row.targetProfile ?? '').trim()
  const routeTargetProfile = (row.route?.targetProfile ?? '').trim()

  if (rowTargetProfile && routeTargetProfile && rowTargetProfile !== routeTargetProfile) {
    return false
  }

  const isLocalBase =
    !base.remoteSource &&
    base.route?.mode !== 'remote' &&
    (!base.connectionKind || base.connectionKind === 'local') &&
    ((!expectedConnectionId && !base.sourceScoped) || expectedConnectionId === 'local')

  if (
    isLocalBase &&
    !row.remoteSource &&
    row.route?.mode !== 'remote' &&
    (!row.connectionKind || row.connectionKind === 'local') &&
    ((!rowConnectionId && !row.sourceScoped) || rowConnectionId === 'local')
  ) {
    if (routeConnectionId && routeConnectionId !== 'local') {
      return false
    }

    const localTargetProfile = routeTargetProfile || rowTargetProfile || (row.name ?? '').trim()

    return Boolean(localTargetProfile) && localTargetProfile === expectedTargetProfile
  }

  if (!expectedConnectionId || botRosterKey(row) !== botRosterKey(base)) {
    return false
  }

  if (rowConnectionId !== expectedConnectionId) {
    return false
  }

  if (routeConnectionId && routeConnectionId !== expectedConnectionId) {
    return false
  }

  const provenTargetProfile = routeTargetProfile || rowTargetProfile

  return Boolean(provenTargetProfile) && provenTargetProfile === expectedTargetProfile
}

function hydrateRosterBotForOpen(inputBot: RosterRow, roster: readonly RosterRow[]): RosterRow {
  if (inputBot.canonical_session) {
    return inputBot
  }

  const matched = roster.find(row => matchesExactRosterOwnerForOpen(inputBot, row))

  if (!matched) {
    return inputBot
  }

  const hydrated: RosterRow & { active_session?: unknown } = {
    ...inputBot,
    ...(matched.canonical_session !== undefined ? { canonical_session: matched.canonical_session } : {}),
    ...(matched.description !== undefined && inputBot.description === undefined
      ? { description: matched.description }
      : {}),
    ...(matched.last_session !== undefined && inputBot.last_session === undefined
      ? { last_session: matched.last_session }
      : {})
  }

  if ('active_session' in matched && (matched as { active_session?: unknown }).active_session !== undefined) {
    hydrated.active_session = (matched as { active_session?: unknown }).active_session
  }

  return hydrated
}

export async function openRosterBot(
  inputBot: RosterRow,
  { intent = 'in-place', label }: OpenRosterBotOptions = {}
): Promise<boolean> {
  const bot = hydrateRosterBotForOpen(inputBot, $lastRoster.get())
  const generation = bumpBotOpenGeneration()
  const correlationId = createBotOpenCorrelationId(generation)
  const startedAt = monotonicNowMs()
  const key = botRosterKey(bot)
  const meta = botRosterMeta(bot, $botMeta.get())
  const canonicalHintId = botCanonicalSessionId(bot)

  host.recordPerfMark?.(correlationId, 'click', {
    botKey: key,
    kind: 'bot-switch',
    ...(canonicalHintId ? { sessionId: canonicalHintId } : {})
  })
  // Keep the currently visible group as a fallback until this explicit action
  // has actually fronted a new owner; a failed open must not steal the center
  // from a group the user was reading.
  const previousGroup = $groupChatWorkspace.get()

  const previousGroupRef = previousGroup
    ? {
        group: previousGroup,
        roomId: String($groupChats.get()[previousGroup]?.roomId || '')
      }
    : null

  haptic('tap')
  saveSelectedRosterBot(bot)
  setBotsWorkspaceOwner(botWorkspaceOwnerKey(bot), bot)
  const dismissedGroup = dismissGroupChatForBotOpen()

  if (!dismissedGroup) {
    $groupChatWorkspace.set(null)
  }

  const restorePreviousGroup = () => {
    if (!previousGroupRef || $groupChatWorkspace.get()) {
      return
    }

    const restoreRef = dismissedGroup || previousGroupRef
    const rooms = $groupChats.get()

    const currentGroup = restoreRef.roomId
      ? Object.keys(rooms).find(
          name => !rooms[name]?.tombstone && String(rooms[name]?.roomId || '') === restoreRef.roomId
        )
      : liveGroupChatNames().includes(restoreRef.group)
        ? restoreRef.group
        : null

    if (!currentGroup) {
      return
    }

    openGroupChat(currentGroup, groupOpenOrigin(currentGroup))
  }

  const fronted = focusExistingBotTab(bot)
  const holdScope = confirmationScopeForBot(bot, generation)

  if (fronted) {
    scheduleCommittedPaintMark(correlationId, fronted.storedSessionId, () => generation === getBotOpenGeneration())

    // The canonical chat is on screen: no source activation, no registry
    // round-trip. Retire every known canonical identity under the bot's owning
    // profile only once fronting succeeds, and record both identities so the
    // reclaim listener and roster-activity refresh treat it like a registry open.
    ackBotChatUnread(bot, fronted.storedSessionId, fronted.registryId)
    $openBotChat.set({ key, openedRegistryId: fronted.registryId, openedSessionId: fronted.storedSessionId })

    // Fronting is presentation-only: do NOT clear any active/failed
    // confirmation hold here — `refreshOpenBotChat` authoritatively validates
    // against the registry (with `writableTipProven`) and clears the hold ONLY
    // after confirmation succeeds. It also forces a resume so stale snapshots
    // pull the latest transcript (#99393) and navigates to any rotated tip.
    refreshOpenBotChat(bot, {
      allowWhileBusy: true,
      clickContext: { correlationId, fronted, generation, intent, key, label, meta, startedAt }
    })

    return true
  }

  // Paint-first in-place fast-path: normal clicks (`intent === 'in-place'`)
  // load into main (not a tile), so they miss `focusExistingBotTab`. When the
  // CURRENT connection's roster snapshot is fresh AND contains this exact
  // clicked owner + canonical tip AND `host.holdSubmitsUntilConfirmed` exists,
  // paint that provisional preview IMMEDIATELY while validating against the
  // canonical title registry in parallel.
  //
  // CRITICAL SAFETY:
  //   1. Use non-throwing `resolveBotConnectionRoute(bot)` — orphaned/removed
  //      owners stay registry-first so they surface the clean missing-owner error.
  //   2. Register a SCOPED `holdSubmitsUntilConfirmed` BEFORE painting so any
  //      prompt or steer sent before registry confirmation resolves waits for
  //      the verdict (`confirmed` / `redirected` / `failed`).
  //   3. NEVER clear unread or PATCH unread during provisional paint — keep read
  //      acknowledgement strictly on the confirmed path.
  //   4. Track preview-open success separately from identity confirmation and
  //      guard against shell focus/navigation away (e.g. clicking a side chat).
  const canonicalHint = bot?.canonical_session
  const maxFreshAgeMs =
    typeof ROSTER_SNAPSHOT_FRESH_MAX_AGE_MS === 'number' ? ROSTER_SNAPSHOT_FRESH_MAX_AGE_MS : 9_000
  const paintedCandidateId = canonicalHint?.id ? String(canonicalHint.resolved_id || canonicalHint.id) : ''
  const routeResolution = resolveBotConnectionRoute(bot)

  const snapshotFreshForBot =
    Boolean(canonicalHint?.id && paintedCandidateId) &&
    (typeof hasFreshRosterCanonicalHint === 'function'
      ? hasFreshRosterCanonicalHint(bot, String(canonicalHint!.id), paintedCandidateId, maxFreshAgeMs)
      : typeof rosterSnapshotAgeMs === 'function' && rosterSnapshotAgeMs() <= maxFreshAgeMs)

  const canFastPaintInPlace =
    intent === 'in-place' &&
    Boolean(canonicalHint?.id) &&
    snapshotFreshForBot &&
    routeResolution.status !== 'owner_removed' &&
    (!routeResolution.route || typeof host.requestProfile === 'function') &&
    typeof host.holdSubmitsUntilConfirmed === 'function' &&
    typeof host.openSession === 'function' &&
    typeof paintCachedCanonicalChat === 'function' &&
    typeof resolveCanonicalChatAfterPaint === 'function'

  if (canFastPaintInPlace && canonicalHint?.id) {
    const paintedId = paintedCandidateId
    const navGuard = createBotOpenNavigationGuard(generation, [canonicalHint.id, paintedId])
    const openingStillCurrent = navGuard.isCurrent

    type ConfirmationVerdict =
      | { reason?: string; status: 'failed'; superseded?: boolean }
      | { sessionId: string; status: 'confirmed' }
      | { sessionId: string; status: 'redirected' }

    let resolveConfirmation!: (verdict: ConfirmationVerdict) => void
    let confirmationSettled = false

    const confirmationPromise = new Promise<ConfirmationVerdict>(resolve => {
      resolveConfirmation = verdict => {
        if (!confirmationSettled) {
          confirmationSettled = true
          resolve(verdict)
        }
      }
    })

    // Arm the SCOPED submit hold BEFORE painting so no user prompt, steer, or
    // unread PATCH can slip onto an unconfirmed preview.
    host.holdSubmitsUntilConfirmed(paintedId, confirmationPromise, holdScope)

    // Track preview-open success separately from identity confirmation so a
    // failed provisional paint is NEVER swallowed into a false `true` return.
    let paintSucceeded = false
    let paintError: unknown = null

    const paintPromise = paintCachedCanonicalChat(bot, { ...canonicalHint, id: canonicalHint.id }, { intent })
      .then(() => {
        paintSucceeded = true
      })
      .catch(error => {
        paintError = error
      })

    try {
      await prepareBotSource(bot)

      if (!openingStillCurrent()) {
        // Supersession must NOT delete the hold to "no hold" while the old
        // preview could still receive a queued drain — mark it superseded/failed.
        resolveConfirmation({ reason: 'Superseded by a newer selection', status: 'failed', superseded: true })
        host.discardPerfTrace?.(correlationId)

        return false
      }

      const validated = await resolveCanonicalChatAfterPaint(bot, paintedId, {
        allowSessionId: navGuard.allowSessionId,
        intent,
        openingStillCurrent
      })

      await paintPromise

      if (!openingStillCurrent()) {
        resolveConfirmation({ reason: 'Superseded by a newer selection', status: 'failed', superseded: true })
        host.discardPerfTrace?.(correlationId)

        return false
      }

      if (!validated) {
        throw new Error(`Could not confirm ${bot.name}'s Bot Chat registry — not opening another chat`)
      }

      // If identity confirmed the same id BUT the provisional preview open
      // threw, nothing is open yet — retry opening authoritatively (or fail!).
      if (!validated.redirected && !paintSucceeded) {
        navGuard.allowSessionId(validated.registryId)
        navGuard.allowSessionId(validated.openedId)

        if (typeof openConfirmedCanonicalChat === 'function') {
          await openConfirmedCanonicalChat(bot, validated.openedId, validated.summary, { intent })
        } else {
          throw paintError ?? new Error(`Could not open ${bot.name}'s Bot Chat`)
        }

        if (!openingStillCurrent()) {
          resolveConfirmation({ reason: 'Superseded by a newer selection', status: 'failed', superseded: true })
          host.discardPerfTrace?.(correlationId)

          return false
        }
      }

      // Confirmation + open succeeded: release held submits (redirecting
      // seamlessly if compression rotated the lineage tip), retire any prior
      // failed hold on the confirmed tip, and ONLY NOW clear unread state.
      resolveConfirmation({
        sessionId: validated.openedId,
        status: validated.redirected ? 'redirected' : 'confirmed'
      })
      host.clearSessionOpenConfirmation?.(validated.openedId, holdScope)

      if (validated.redirected) {
        host.bindPerfTraceSession?.(correlationId, validated.openedId, null)
      }

      ackBotChatUnread(bot, validated.openedId)
      $openBotChat.set({
        key,
        openedRegistryId: validated.registryId,
        openedSessionId: validated.openedId
      })

      return true
    } catch (error) {
      const reason = error instanceof Error ? error.message : String(error || 'Could not confirm Bot Chat registry')
      // Fail-closed: latch refusal for any held or subsequent send on this
      // unconfirmed preview until an authoritative confirmed reopen clears it.
      resolveConfirmation({ reason, status: 'failed' })
      host.discardPerfTrace?.(correlationId)

      if (openingStillCurrent()) {
        if ($openBotChat.get()?.key === key) {
          $openBotChat.set(null)
        }

        restorePreviousGroup()
        const phase = readBotOpenFailurePhase(error, 'open_session')
        logBotOpenFailure(correlationId, phase, key, startedAt, error)
        notifyBotOpenFailure(error, bot, phase === 'prepare_source' ? 'reach' : 'open', {
          botName: label || displayName(bot, meta),
          explain: Boolean(label)
        })
      }

      return false
    } finally {
      navGuard.dispose()
    }
  }

  // The click missed an already-open tab and was not eligible for paint-first.
  // Publish the target before the cold backend start so the row can acknowledge
  // it in this same turn (#120277). Highlight, routing, drafts, and running
  // turns are unchanged.
  const registryGuard = createBotOpenNavigationGuard(generation, [canonicalHint?.id, canonicalHint?.resolved_id])
  $pendingBotOpen.set({ generation, key })

  try {
    // The click is the user's own open: a parked window machine (a Cloud primary waiting on its
    // Sign in again prompt) is redialed first, as Reconnect would.
    await host.prepareUserOpen(bot.connectionId ?? null)
    // Activation selects this row's source only. Canonical identity is resolved
    // after that by the owner profile's "Bot Chat" title registry.
    await prepareBotSource(bot)
  } catch (error) {
    host.discardPerfTrace?.(correlationId)

    if (registryGuard.isCurrent()) {
      $openBotChat.set(null)
      restorePreviousGroup()
      logBotOpenFailure(correlationId, readBotOpenFailurePhase(error, 'prepare_source'), key, startedAt, error)
      notifyBotOpenFailure(error, bot, 'reach', label ? { botName: label, explain: true } : undefined)
    }

    registryGuard.dispose()
    settlePendingBotOpen(generation)

    return false
  }

  if (!registryGuard.isCurrent()) {
    host.discardPerfTrace?.(correlationId)
    registryGuard.dispose()
    settlePendingBotOpen(generation)

    return false
  }

  try {
    const opened = await openBotCanonicalChat(bot, {
      allowSessionId: registryGuard.allowSessionId,
      intent,
      openingStillCurrent: registryGuard.isCurrent
    })

    if (!registryGuard.isCurrent()) {
      host.discardPerfTrace?.(correlationId)
      settlePendingBotOpen(generation)

      return false
    }

    if (opened) {
      // Authoritatively retire any prior latched failed confirmation hold for
      // this exact `(connectionId, targetProfile, openedId)`.
      host.clearSessionOpenConfirmation?.(opened.openedId, holdScope)

      if (canonicalHintId && opened.openedId !== canonicalHintId) {
        host.bindPerfTraceSession?.(correlationId, opened.openedId, null)
      }

      // Retire both the durable registry id and the compression-lineage tip under
      // the bot's owning profile once the chat actually opened — a failed or
      // superseded open leaves the unread indicator intact.
      ackBotChatUnread(bot, opened.openedId, opened.registryId)

      // This is not an identity preference: opening already completed through
      // the name registry. Keep only enough ephemeral state to release the
      // claim if another tab later claims the center. Track BOTH identities —
      // session focus reports the compression-lineage tip (openedId), not the
      // durable registry row, and matching focus against the registry id
      // alone released this claim on the first click of every compressed
      // Bot Chat.
      $openBotChat.set({
        key,
        openedRegistryId: opened.registryId,
        openedSessionId: opened.openedId
      })
      settlePendingBotOpen(generation)

      return true
    }

    // A current click always lands on Bot Chat: openBotCanonicalChat finds it
    // or creates it as the canonical row. Never fall through to a generic new
    // chat — that opened an unrelated draft beside the real one (#130980).
    throw new Error(`Could not confirm ${bot.name}'s Bot Chat registry — not opening another chat`)
  } catch (error) {
    host.discardPerfTrace?.(correlationId)

    if (registryGuard.isCurrent()) {
      $openBotChat.set(null)
      restorePreviousGroup()
      logBotOpenFailure(correlationId, readBotOpenFailurePhase(error, 'open_session'), key, startedAt, error)
      notifyBotOpenFailure(error, bot, 'open', { botName: label || displayName(bot, meta), explain: Boolean(label) })
    }

    settlePendingBotOpen(generation)

    return false
  } finally {
    registryGuard.dispose()
  }
}

/** Bot-open handoff: capture the selected group and retire its registered
 * main tab (or clear the in-panel selection) before async source prep /
 * canonical open. */
function dismissGroupChatForBotOpen(): null | { group: string; roomId: string } {
  const group = $groupChatWorkspace.get()

  if (!group) {
    return null
  }

  const roomId = String($groupChats.get()[group]?.roomId || '')
  closeGroupChatMainTab(group)

  return {
    group,
    roomId
  }
}
