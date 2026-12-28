/**
 * The two roster actions that reach outside a component: the unread/toast
 * poll every roster refresh feeds, and the click path that fronts one exact
 * bot's canonical chat.
 *
 * They sit beside the surfaces rather than inside them — the bot row, the
 * roster pane and the plugin's own lifecycle all invoke them, and none of
 * them can own an action the others call without importing a sibling surface.
 */

import {
  ackStoredSessionId,
  atom,
  chatInView,
  DEFAULT_SESSION_HYDRATION_TIMEOUT_MS,
  haptic,
  host,
  listenChatInView,
  markSessionUnreadFinished,
  setBotChatUnreadOwners,
  setHiddenChatReadRows,
  waitForBotChatReply
} from '@hermes/plugin-sdk'
import type { HiddenChatRead } from '@hermes/plugin-sdk'

import { $openBotChat, $pendingBotOpen, $selectedBot, lastToastedPreview, saveSelectedRosterBot } from './bot-state'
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
  advanceRosterRevision,
  botUnreadConnection,
  botUnreadKey,
  botUnreadProfile,
  readPolledChat,
  readThrough,
  rosterWatermarks,
  unavailableSource
} from './remote-roster'
import type { RosterWatermark } from './remote-roster'
import {
  botRosterMeta,
  botWorkspaceOwnerKey,
  resolveBotConnectionRoute,
  setBotsWorkspaceOwner
} from './routing'
import { botCanonicalSessionId } from './row-helpers'
import { bumpBotOpenGeneration, getBotOpenGeneration, getPluginCtx, ID } from './shared'
import type { CanonicalSession, RosterRow } from './types'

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

/** Retire every distinct canonical session id under the bot's owning profile. */
function ackBotCanonicalIds(bot: RosterRow, ids: readonly (null | string | undefined)[]) {
  const profile = botUnreadProfile(bot)
  const connection = botUnreadConnection(bot)
  const seen = new Set<string>()

  for (const id of ids) {
    if (id && !seen.has(id)) {
      seen.add(id)
      if (connection) {
        ackStoredSessionId(id, profile, connection)
      }
      if (!bot.remoteSource) {
        ackStoredSessionId(id, profile)
      }
    }
  }
}

function isOwnerFocusedOnBot(
  bot: RosterRow,
  focusedOwner: { connectionId?: null | string; profile?: null | string } | null | undefined
): boolean {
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

  return isOwnerFocusedOnBot(bot, host.state.focusedSessionOwner?.get?.())
}

// A live finish can be read and left before the roster sees idle. Order
// overlapping polls behind that one owner read, not behind a window timer.
const reading = new Map<string, { poll?: RosterRow }>()
const confirming = new Map<string, RosterWatermark>()
const readRevision = new Map<string, number>()
let connectionRevision = 0
// A roster idle can beat the matching socket idle. Once the roster has
// delivered that turn, a late socket edge must not undo an intervening read.
const liveTurns = new Map<string, { root: string; revision: number; polled: boolean }>()

// A pre-open draft cannot erase a confirmed title lookup. Likewise, an
// older working poll cannot re-arm a turn we just watched finish.
function predatesRead(bot: RosterRow) {
  const floor = Math.max(connectionRevision, readRevision.get(botUnreadKey(bot)) ?? 0)
  return bot.rosterRevision != null && bot.rosterRevision < floor
}

async function observeLiveRead(bot: RosterRow, chat: CanonicalSession) {
  const key = botUnreadKey(bot)
  const before = rosterWatermarks.get(key)
  const revision = advanceRosterRevision()
  const flight: { poll?: RosterRow } = {}
  reading.set(key, flight)
  const observed = await readThrough(bot)
  if (reading.get(key) !== flight) {
    return
  }

  reading.delete(key)
  if (rosterWatermarks.get(key) !== before) {
    return
  }

  const tip = chat.resolved_id || chat.id
  if (tip && revision > (readRevision.get(key) ?? 0) && !liveTurns.has(key)) {
    // The socket already confirmed this finish. If the snapshot timed out,
    // remember the read until idle, not a guessed new message count. Any
    // later working poll replaces this pending turn, even at the same time.
    if (observed === undefined) {
      readRevision.set(key, revision)
      const count = before?.pending?.tip === tip ? before.pending.count : undefined
      observePending(key, { tip, count, read: true })
    } else if (observed?.tip === tip && (!observed.turn || observed.turn === 'unknown')) {
      readRevision.set(key, revision)
      observeCanonical(key, observed.chat)
    }
  }
  if (flight.poll) {
    trackInboundActivity([flight.poll])
  }
}

// The last backend read state applied per bot, with the revision of the page that
// carried it. Each new state is applied once, and never from a page issued before
// the one already applied or before this window's last live turn edge, so an
// out-of-date page can neither clear a dot lit since nor light one read since.
const backendReads = new Map<string, { revision: number; state: string }>()
const turnEdges = new Map<string, number>()

function predatesBackendRead(bot: RosterRow, key = botUnreadKey(bot)) {
  const floor = Math.max(backendReads.get(key)?.revision ?? 0, turnEdges.get(key) ?? 0)

  return bot.rosterRevision != null && bot.rosterRevision < floor
}

/** The gateway already counts this page's Bot Chat as read: its watermark covers the newest message. */
function readOnBackend(bot: RosterRow) {
  const chat = bot.canonical_session

  return chat?.unread === false && (chat.last_read_at ?? 0) > 0 && !predatesBackendRead(bot)
}

/** The focused chat's transcript is in front of the user (core's rule); legacy hosts have no such signal. */
const focusedChatInView = () => !host.state.focusedStoredSessionId || chatInView(host.state.focusedStoredSessionId.get())

/** Backend read state is shared by every device. A new read that covers the tip
 *  retires this window's dot (read elsewhere); a new unread lights it unless the
 *  chat is in view (a reply landed while this device was away, or behind a page).
 *  Older gateways send no watermark and are left to the activity poll. Returns
 *  false for a page too old to apply. */
function reconcileBackendRead(bot: RosterRow, chat: CanonicalSession): boolean {
  const key = botUnreadKey(bot)
  if (!chat.id || predatesBackendRead(bot, key)) {
    return false
  }

  const seen = backendReads.get(key)
  const state = JSON.stringify([chat.resolved_id || chat.id, chat.last_read_at, chat.unread === true, chat.message_count])
  backendReads.set(key, { revision: bot.rosterRevision ?? seen?.revision ?? 0, state })
  if (seen?.state === state) {
    return true
  }

  if (chat.unread === true) {
    if (!(isActivityOnScreen(bot, chat, true) && focusedChatInView())) {
      // Keyed like the activity poll's mark (notifyActivity), so one ack clears both.
      const connection = botUnreadConnection(bot)
      if (connection) {
        markSessionUnreadFinished(chat.id, botUnreadProfile(bot), connection)
      } else {
        markSessionUnreadFinished(chat.resolved_id || chat.id, botUnreadProfile(bot))
      }
    }
  } else if ((chat.last_read_at ?? 0) > 0) {
    ackBotCanonicalIds(bot, [chat.id, chat.resolved_id])
  }

  return true
}

/** The Bot Chat as core's open-chat read sees it, so opening it here (or a reply landing while it
 *  shows) moves the watermark the other devices read. Older gateways send none and are skipped. */
function hiddenChatRead(bot: RosterRow, chat: CanonicalSession): HiddenChatRead | undefined {
  if (!chat.id || chat.last_read_at === undefined) {
    return undefined
  }

  const id = chat.resolved_id || chat.id

  return {
    id,
    otherIds: [chat.id, ...(chat.earlier_ids ?? [])].filter(other => other !== id),
    profile: botUnreadProfile(bot),
    connectionId: botUnreadConnection(bot),
    unread: chat.unread === true,
    lastReadAt: chat.last_read_at,
    messageCount: chat.message_count ?? 0
  }
}

/** A tab can focus the resolved tip without a roster click. Retire the
 * stable root marker only when both the session and its owner match. */
export function bindRosterReads() {
  // Live events can precede the first hydrated roster after creation. Keep
  // the confirmed identity across missing metadata, never for navigation.
  const known = new Map<string, CanonicalSession>()
  const acknowledge = () => {
    const owners = []
    for (const bot of $lastRoster.get()) {
      const key = botUnreadKey(bot)
      const chat = known.get(key)
      const connectionId = botUnreadConnection(bot)
      if (!chat?.id || !connectionId) {
        continue
      }

      const profile = botUnreadProfile(bot)
      // Seen only while its transcript is in front of the user, as core's reads require.
      const focused = isActivitySessionFocused(bot, chat) && focusedChatInView()
      const onRead = () => void observeLiveRead(bot, chat)
      const root = chat.id
      const onStart = () => {
        if (rosterWatermarks.get(key)?.pending?.read) {
          observePending(key, undefined)
        }
        const revision = advanceRosterRevision()
        liveTurns.set(key, { root, revision, polled: false })
        turnEdges.set(key, revision)
      }
      const consumePolledFinish = () => {
        const turn = liveTurns.get(key)
        liveTurns.delete(key)
        turnEdges.set(key, advanceRosterRevision())

        return turn?.root === root && turn.polled
      }
      const onRotate = (tip: string) => {
        readRevision.set(key, advanceRosterRevision())
        known.set(key, { id: chat.id, resolved_id: tip })
        acknowledge()
      }
      owners.push({
        connectionId,
        profile,
        alias: bot.name,
        id: root,
        tip: chat.resolved_id,
        focused,
        onStart,
        consumePolledFinish,
        onRead,
        onRotate
      })
      if (focused) {
        ackStoredSessionId(chat.id, profile, connectionId)
      }
    }
    setBotChatUnreadOwners(owners)
  }
  // Switching query keys can replay a cached draft. It may paint while the
  // new request runs, but it can't erase a newer chat identity or read.
  const stopConnection = host.state.connectionId.listen(() => {
    connectionRevision = advanceRosterRevision()
  })
  const stopOwner = host.state.focusedSessionOwner?.listen?.(acknowledge)
  // Covering the chat or leaving the window changes what counts as seen, between roster pages too.
  const stopView = listenChatInView(acknowledge)
  // The last read state published per bot. A page too old to apply, or a source
  // that did not answer, keeps it, so the chat's read can still be recorded.
  const published = new Map<string, HiddenChatRead>()
  const stopRoster = $lastRoster.subscribe(rows => {
    const listed = new Set<string>()
    for (const bot of rows) {
      const key = botUnreadKey(bot)
      listed.add(key)
      if (unavailableSource(bot) || predatesRead(bot)) {
        continue
      }

      if (bot.canonical_session === null) {
        known.delete(key)
        liveTurns.delete(key)
        backendReads.delete(key)
        turnEdges.delete(key)
        published.delete(key)
      } else if (bot.canonical_session?.id) {
        const { id, resolved_id } = bot.canonical_session
        known.set(key, { id, resolved_id })
        if (reconcileBackendRead(bot, bot.canonical_session)) {
          const read = hiddenChatRead(bot, bot.canonical_session)
          if (read) {
            published.set(key, read)
          } else {
            published.delete(key)
          }
        }
      }
    }
    for (const key of published.keys()) {
      if (!listed.has(key)) {
        published.delete(key)
      }
    }
    setHiddenChatReadRows(ID, [...published.values()])
    acknowledge()
  })
  const stopOpen = $openBotChat.listen(open => {
    if (open?.openedRegistryId) {
      const key = open.unreadKey ?? open.key
      readRevision.set(key, advanceRosterRevision())
      known.set(key, { id: open.openedRegistryId, resolved_id: open.openedSessionId })
      acknowledge()
    }
  })

  return () => {
    stopConnection()
    connectionRevision = 0
    stopOwner?.()
    stopView()
    stopRoster()
    stopOpen()
    reading.clear()
    confirming.clear()
    liveTurns.clear()
    readRevision.clear()
    backendReads.clear()
    turnEdges.clear()
    setBotChatUnreadOwners([])
    setHiddenChatReadRows(ID, [])
  }
}

/** Session id for the exact conversation returned by `botActivitySession`:
 *  uses the lineage tip (`resolved_id`) when present, else `id`, and returns
 *  `null` when the advancing row carries no usable id (older gateway) rather
 *  than misattributing activity to an unchanged sibling chat. */
function activitySessionId(activity: ReturnType<typeof botActivitySession> | undefined): null | string {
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
  activity: ReturnType<typeof botActivitySession>,
  isCanonicalActivity: boolean
): boolean {
  return host.state.focusedStoredSessionId
    ? isActivitySessionFocused(bot, activity)
    : isCanonicalActivity && $selectedBot.get() === botSelectionKey(bot)
}

// After a failed read-through, allow for one prompt and answer (or the
// answer to a sampled prompt). Prefer a notice to swallowing a larger
// jump, e.g. tool rows. Without counts we only have the next idle edge.
function reconcilesRead(previous: RosterWatermark | undefined, tip: string, count?: number) {
  const pending = previous?.pending
  if (!pending?.read || pending.tip !== tip) {
    return false
  }

  const prior = previous?.canonical
  const baseline = prior === null ? 0 : prior?.count
  if (count == null || baseline == null || (prior && prior.tip !== tip)) {
    return true
  }

  return count <= Math.max(baseline + 2, (pending.count ?? 0) + 1)
}

// The gateway throttles last_active. A read during a stream and the final
// reply (or several complete turns) can all carry the same heartbeat.
function observeCanonical(key: string, chat: CanonicalSession | null | undefined, activityAt = 0): boolean {
  const previous = rosterWatermarks.get(key)
  const before = previous?.canonical
  const at = chat?.last_active || 0
  const tip = chat?.resolved_id || chat?.id
  const lastActive = Math.max(previous?.lastActive ?? 0, activityAt, at)

  if (!tip || at < (before?.at ?? 0)) {
    rosterWatermarks.set(key, chat === null ? { lastActive, canonical: null } : { ...previous, lastActive })

    return false
  }

  const count = chat?.message_count
  const priorCount = before?.tip === tip ? before.count : undefined
  if (priorCount != null && count != null) {
    rosterWatermarks.set(key, { lastActive, canonical: { tip, at, count: Math.max(priorCount, count) } })

    return count > priorCount && !reconcilesRead(previous, tip, count)
  }

  rosterWatermarks.set(key, { lastActive, canonical: { tip, at, count: count ?? priorCount } })

  // Only an explicit draft (null), a previous chat or a live edge is a
  // baseline. Side history alone doesn't make the first real answer new.
  const advanced = (before !== undefined && at > (before?.at ?? 0)) || previous?.pending?.tip === tip

  return advanced && !reconcilesRead(previous, tip, count)
}

function observePending(key: string, pending: RosterWatermark['pending'], lastActive = 0) {
  const prev = rosterWatermarks.get(key)
  const refreshing = pending === prev?.pending ? prev?.refreshing : undefined
  rosterWatermarks.set(key, { ...prev, lastActive: Math.max(prev?.lastActive ?? 0, lastActive), pending, refreshing })
}

function recordPolledFinish(bot: RosterRow) {
  const turn = liveTurns.get(botUnreadKey(bot))
  if (
    turn &&
    turn.root === bot.canonical_session?.id &&
    (bot.rosterRevision == null || bot.rosterRevision >= turn.revision)
  ) {
    turn.polled = true
  }
}

// Discovery can finish after the active roster paints. Seed each owner on
// its first real answer, never from a missing field or a retained row.
function advancedActivity(bot: RosterRow, key: string) {
  if (bot.remoteSource && unavailableSource(bot)) {
    return null
  }

  const prev = rosterWatermarks.get(key)
  const sideAt = bot.last_session?.last_active || 0
  const chat = bot.canonical_session
  const tip = chat?.resolved_id || chat?.id
  const lastActive = Math.max(sideAt, chat?.last_active || 0)
  if (bot.remoteSource && (chat === undefined || bot.remoteTurn === 'unknown')) {
    if (lastActive) {
      observePending(key, prev?.pending, lastActive)
    }

    return null
  }

  // A prompt can advance last_active before its reply. Leave the edge for
  // the first finished poll, including a turn already running at discovery.
  if (bot.remoteTurn) {
    observePending(key, tip ? { tip, count: chat?.message_count } : undefined, lastActive)

    return null
  }

  // The active source also tracks visible sessions. An inactive source
  // supplies only the Bot Chat's dot, even when a side chat is newer.
  return finishedActivity(bot, key, lastActive, prev)
}

// Only a confirmed draft starts at zero. First discovery of an existing
// conversation or a different compression tip has no count baseline.
function countAdvanced(before: RosterWatermark | undefined, tip: string, count?: number) {
  const prior = before?.canonical
  const baseline = prior === null ? 0 : prior?.tip === tip ? prior.count : undefined

  return baseline != null && count != null && count > baseline
}

// Idle proves a reply finished, not that the user saw it. Keep the count
// deliverable on leaving until the focused transcript covers this sample.
function deferFocusedRefresh(bot: RosterRow, chat: CanonicalSession, before?: RosterWatermark) {
  const tip = chat.resolved_id || chat.id
  if (!before || !bot.route || !tip || !countAdvanced(before, tip, chat.message_count)) {
    return false
  }
  if (reconcilesRead(before, tip, chat.message_count) || !isActivitySessionFocused(bot, chat)) {
    return false
  }

  // Defer only the Bot Chat. A newer side chat in the same remote
  // snapshot must not be announced again when the gateway activates.
  before.lastActive = Math.max(before.lastActive, bot.last_session?.last_active || 0)
  void refreshObservedChat(bot, chat, before)
  advanceRosterRevision()

  return true
}

// The activity counter includes deactivated prompts and model-only rows.
// Only the display count can be compared with a painted transcript.
function waitForPaint(bot: RosterRow, chat: CanonicalSession, focused: () => boolean) {
  const id = chat.resolved_id || chat.id
  const count = chat.live_message_count ?? chat.message_count
  if (!id || !count) {
    return false
  }

  const owner = { connectionId: botUnreadConnection(bot), profile: botUnreadProfile(bot), id }
  return waitForBotChatReply(owner, count, focused, DEFAULT_SESSION_HYDRATION_TIMEOUT_MS)
}

async function refreshObservedChat(bot: RosterRow, chat: CanonicalSession, before: RosterWatermark) {
  const key = botUnreadKey(bot)
  const tip = chat.resolved_id || chat.id
  const count = chat.message_count
  if (!tip || !count || (before.refreshing?.tip === tip && before.refreshing.count === count)) {
    return
  }

  const turn = liveTurns.get(key)
  const generation = getBotOpenGeneration()
  const refresh = refreshOpenBotChat(bot)
  if (!refresh) {
    return
  }

  const sample = { tip, count }
  before.refreshing = sample
  const focused = () => generation === getBotOpenGeneration() && isActivitySessionFocused(bot, chat)
  const painted = await waitForPaint(bot, chat, focused)
  const opened = painted && (await refresh)
  // A newer count, read or working edge supersedes this attempt. On a
  // timeout leave the same count eligible for the next regular refresh.
  const current = rosterWatermarks.get(key)
  if (current?.refreshing !== sample) {
    return
  }

  current.refreshing = undefined
  if (
    opened &&
    opened.openedId === tip &&
    opened.registryId === chat.id &&
    !reading.has(key) &&
    liveTurns.get(key) === turn &&
    !predatesRead(bot) &&
    focused()
  ) {
    observeCanonical(key, chat)
    recordPolledFinish(bot)
  }
}

// An active profiles.list has no turn status. Confirm ambiguous advances on
// the owner, off the paint path. A read, live finish or newer poll wins.
async function confirmActiveTurn(bot: RosterRow, key: string, chat: CanonicalSession, tip: string) {
  const turn = liveTurns.get(key)
  if (!bot.route || unavailableSource(bot) || (turn && (bot.rosterRevision ?? Infinity) < turn.revision)) {
    return
  }

  const before = rosterWatermarks.get(key)!
  confirming.set(key, before)
  const { canonical_session: latest, remoteTurn } = await readPolledChat(bot, bot.route, chat, true)
  if (confirming.get(key) !== before) {
    return
  }

  confirming.delete(key)
  if (rosterWatermarks.get(key) !== before || liveTurns.get(key) !== turn || reading.has(key) || predatesRead(bot)) {
    return
  }

  if (remoteTurn && remoteTurn !== 'unknown') {
    // The final message may already be present while the owner still
    // reports working. Retry on a regular refresh even if nothing changed.
    observePending(key, { tip, count: latest.message_count })
    advanceRosterRevision()
  } else if (deferFocusedRefresh(bot, latest, before)) {
    return
  } else if (remoteTurn === 'unknown') {
    advanceRosterRevision()
  } else if (observeCanonical(key, latest)) {
    recordPolledFinish(bot)
    notifyActivity({ ...bot, canonical_session: latest }, key, latest)
  }
}

function deferCanonicalTurn(bot: RosterRow, key: string, lastActive: number, prev: RosterWatermark | undefined) {
  const chat = bot.canonical_session
  const tip = chat?.resolved_id || chat?.id
  if (!chat || !tip) {
    return false
  }

  if (bot.remoteSource) {
    return deferFocusedRefresh(bot, chat, prev)
  }

  const turn = liveTurns.get(key)
  const live = turn && turn.root === chat.id && !turn.polled
  const prompt = prev?.pending?.tip === tip ? prev.pending : undefined
  if (!live && !prompt && !countAdvanced(prev, tip, chat.message_count)) {
    return false
  }

  // A legacy host without a keyed route can't confirm a pending prompt.
  if (!bot.route) {
    return Boolean(prompt && (prompt.count == null || chat.message_count == null || chat.message_count <= prompt.count))
  }

  observePending(key, prompt, lastActive)
  void confirmActiveTurn(bot, key, chat, tip)

  return true
}

function finishedActivity(bot: RosterRow, key: string, lastActive: number, prev: RosterWatermark | undefined) {
  const chat = bot.canonical_session
  const activity = bot.remoteSource ? chat : botActivitySession(bot)
  const visibleAdvance = !bot.remoteSource && prev && (activity?.last_active || 0) > prev.lastActive
  const pending = prev?.pending
  if (deferCanonicalTurn(bot, key, lastActive, prev)) {
    return visibleAdvance && activity !== chat ? activity : null
  }

  const canonicalAdvanced = observeCanonical(key, chat, lastActive)
  if (canonicalAdvanced && (bot.remoteSource || pending)) {
    recordPolledFinish(bot)
    if (visibleAdvance && activity && activity !== chat) {
      notifyActivity(bot, key, activity)
    }

    return chat
  }
  if (!visibleAdvance || (pending?.read && activity === chat && pending.tip === activitySessionId(activity))) {
    lastToastedPreview.set(key, (activity?.preview || '').trim())

    return null
  }

  return activity
}

/** The canonical Bot Chat is hidden from the ordinary session list, and a
 *  delivery from another machine never touches this window's live turn edge.
 *  Polling is the only unread signal for that conversation. */
export function trackInboundActivity(roster: RosterRow[]) {
  for (const bot of roster) {
    if (predatesRead(bot)) {
      continue
    }
    const key = botUnreadKey(bot)
    // A retained or unreachable row supersedes the check, not the watermark.
    confirming.delete(key)
    const flight = reading.get(key)
    if (flight) {
      flight.poll = bot
      continue
    }

    const activity = advancedActivity(bot, key)

    if (activity) {
      notifyActivity(bot, key, activity)
    }
  }
}

function notifyActivity(bot: RosterRow, key: string, activity: NonNullable<ReturnType<typeof botActivitySession>>) {
  const canonical = activity === bot.canonical_session
  if (isActivityOnScreen(bot, activity, canonical)) {
    if (canonical) {
      void refreshOpenBotChat(bot)
    }

    // Focused behind a page or in a window left alone is not seen: the dot stays for it.
    if (!canonical || focusedChatInView()) {
      return
    }
  }

  // Read on another device before this page: the activity is not new to the user.
  if (canonical && readOnBackend(bot)) {
    return
  }

  // Compression rotates Bot Chat's tip. Use the root for its dot, but never
  // attribute an advance in a visible side session to that hidden chat.
  const id = activitySessionId(activity)
  if (id) {
    const connection = canonical && botUnreadConnection(bot)
    if (connection) {
      markSessionUnreadFinished(activity.id || id, botUnreadProfile(bot), connection)
    } else {
      markSessionUnreadFinished(id, botUnreadProfile(bot))
    }
  }

  // Hidden bots accumulate silently. Deduplicate toasts, not unread marks.
  const preview = (activity.preview || '').trim()
  const meta = botRosterMeta(bot, $botMeta.get())
  if (meta?.hidden || lastToastedPreview.get(key) === preview) {
    return
  }

  lastToastedPreview.set(key, preview)
  if ($activityToasts.get()) {
    const label = displayName(bot, meta)
    const inbound = /^Message from/i.test(preview)
    host.notify({
      kind: 'info',
      title: inbound ? `\uD83E\uDD16 New message for ${label}` : `${label} has new activity`,
      message: preview.slice(0, 140) || 'Open the chat to see it.'
    })
  }
}

// Fronting a warm tile doesn't wait for hydration. Don't consume a
// reply between polls just because the old runtime was still usable.
async function frontedReplyVisible(bot: RosterRow, chat: CanonicalSession, openingStillCurrent: () => boolean) {
  const key = botUnreadKey(bot)
  const before = rosterWatermarks.get(key)
  const focused = () => openingStillCurrent() && isActivitySessionFocused(bot, chat)
  const painted = await waitForPaint(bot, chat, focused)
  return painted && focused() && rosterWatermarks.get(key) === before
}

// session.list proves identity but carries no last_active. A reply can
// finish between polls, so sample before reopening the transcript.
function observeFrontedRead(
  bot: RosterRow,
  generation: number,
  key: string,
  turn: { polled: boolean; revision: number; root: string } | undefined,
  opened: { openedId: string; registryId: string },
  observedPromise: Promise<Awaited<ReturnType<typeof readThrough>> | undefined>,
  { requireClaim = false }: { requireClaim?: boolean } = {}
) {
  const openBefore = $openBotChat.get()
  if (requireClaim && !openBefore) {
    return
  }

  const frontedGuard = createBotOpenNavigationGuard(generation, [opened.registryId, opened.openedId])
  let claimLost = false
  const stopClaim = $openBotChat.listen(next => {
    if (openBefore && next !== openBefore) {
      claimLost = true
    }
  })
  let ownerLost = false
  const stopOwner = host.state.focusedSessionOwner?.listen?.(next => {
    const currentFocused = String(host.state.focusedStoredSessionId?.get?.() ?? '').trim()
    if (currentFocused && !isOwnerFocusedOnBot(bot, next)) {
      ownerLost = true
    }
  })
  const stillCurrent = () =>
    !claimLost &&
    !ownerLost &&
    frontedGuard.isCurrent() &&
    (!openBefore || $openBotChat.get() === openBefore)
  void observedPromise
    .then(async observed => {
      if (
        !stillCurrent() ||
        !observed ||
        observed.turn === 'unknown' ||
        !isActivitySessionFocused(bot, observed.chat) ||
        observed.tip !== opened.openedId
      ) {
        return
      }

      if (observed.turn) {
        observePending(key, { tip: observed.tip })
      } else {
        if (observed.chat.message_count) {
          const visible = await frontedReplyVisible(bot, observed.chat, stillCurrent)
          if (!visible || liveTurns.get(key) !== turn) {
            return
          }
        }
        observeCanonical(key, observed.chat)
        if (turn && turn === liveTurns.get(key) && turn.root === opened.registryId) {
          turn.polled = true
        }
      }
    })
    .catch(() => undefined)
    .finally(() => {
      stopOwner?.()
      stopClaim()
      frontedGuard.dispose()
    })
}

async function openAndObserve(
  bot: RosterRow,
  generation: number,
  intent: BotChatOpenIntent,
  guard?: BotOpenNavigationGuard
) {
  const openingStillCurrent = guard?.isCurrent ?? (() => generation === getBotOpenGeneration())
  const key = botUnreadKey(bot)
  const turn = liveTurns.get(key)
  const observed = await readThrough(bot, Boolean(turn && !turn.polled))
  if (!openingStillCurrent()) {
    return null
  }

  const opened = await openBotCanonicalChat(bot, {
    allowSessionId: guard?.allowSessionId,
    intent,
    openingStillCurrent
  })
  if (
    opened &&
    openingStillCurrent() &&
    observed &&
    observed.turn !== 'unknown' &&
    observed.tip === opened.openedId
  ) {
    if (observed.turn) {
      observePending(key, { tip: observed.tip })
    } else {
      observeCanonical(key, observed.chat)
      if (turn && turn === liveTurns.get(key) && turn.root === opened.registryId) {
        turn.polled = true
      }
    }
  }

  return opened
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
    claim: { key: string; unreadKey?: string }
    correlationId: string
    fronted: { registryId: string; storedSessionId: string }
    frontedHeld?: boolean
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
  restrictAllowedIds: (ids: readonly (null | string | undefined)[]) => void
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
  let sawStoredFocus = Boolean(initialFocused && allowedIds.has(initialFocused))
  let sawTargetFocus = sawStoredFocus
  let navigatedAway = false

  const unsubFocus = host.state.focusedStoredSessionId?.listen?.(next => {
    const clean = String(next ?? '').trim()

    if (!clean) {
      if (sawStoredFocus || Boolean(initialFocused)) {
        navigatedAway = true
      }

      return
    }

    if (allowedIds.has(clean)) {
      sawStoredFocus = true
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

    if (!currentFocused && sawStoredFocus) {
      return false
    }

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
    isCurrent,
    restrictAllowedIds: ids => {
      allowedIds.clear()
      for (const id of ids) {
        if (typeof id === 'string' && id.trim()) {
          allowedIds.add(id.trim())
        }
      }
    }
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
  registryId?: null | string,
  options?: { authoritativeOnly?: boolean; excludeSessionId?: null | string }
): void {
  // The persisted half of clear-on-open. The transient dot is retired by
  // core's own selection path once the chat lands; this retires every known
  // canonical identity under the bot's owning profile once open/focus succeeds.
  // On a lineage redirect, acknowledge ONLY the authoritative returned ids and
  // never the superseded provisional preview id.
  const authoritativeIds = [registryId, openedSessionId]
  const excluded = options?.excludeSessionId?.trim() || ''
  const ids = (options?.authoritativeOnly
    ? authoritativeIds
    : [
        ...authoritativeIds,
        botCanonicalSessionId(bot),
        bot.canonical_session?.id,
        bot.canonical_session?.resolved_id
      ]
  ).filter(candidate => !excluded || candidate?.trim() !== excluded)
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

  // Only a user open can read through a newer snapshot. An automatic
  // refresh may be a no-op if another tab takes focus during the request.
  // Dispatch readThrough on the same tick BEFORE reopening the transcript
  // without blocking confirmation-hold release or rotated-tip replacement
  // behind profiles.list or waitForBotChatReply.
  const generation = clickContext?.generation ?? getBotOpenGeneration()
  const guard = createBotOpenNavigationGuard(generation, canonicalIds)
  const openingStillCurrent = guard.isCurrent
  const frontedKey = allowWhileBusy ? botUnreadKey(bot) : null
  const frontedTurn = frontedKey ? liveTurns.get(frontedKey) : undefined
  const frontedObservedPromise = allowWhileBusy
    ? readThrough(bot, Boolean(frontedTurn && !frontedTurn.polled)).catch(() => undefined)
    : null
  const refresh = openBotCanonicalChat(bot, {
    allowSessionId: guard.allowSessionId,
    background: true,
    openingStillCurrent
  })

  return refresh
    .then(async refreshed => {
      if (!refreshed) {
        return null
      }

      if (!clickContext) {
        if (frontedObservedPromise && frontedKey && openingStillCurrent()) {
          observeFrontedRead(bot, generation, frontedKey, frontedTurn, refreshed, frontedObservedPromise)
        }

        return refreshed
      }

      const holdScope = confirmationScopeForBot(bot, generation)

      if (refreshed.openedId === clickContext.fronted.storedSessionId) {
        if (!openingStillCurrent()) {
          return
        }

        host.clearSessionOpenConfirmation?.(refreshed.openedId, holdScope)

        if (refreshed.registryId && refreshed.registryId !== refreshed.openedId) {
          host.clearSessionOpenConfirmation?.(refreshed.registryId, holdScope)
        }

        if (refreshed.registryId !== clickContext.fronted.registryId) {
          $openBotChat.set({
            ...clickContext.claim,
            openedRegistryId: refreshed.registryId,
            openedSessionId: refreshed.openedId
          })
        }

        if (clickContext.frontedHeld) {
          ackBotChatUnread(bot, refreshed.openedId, refreshed.registryId, { authoritativeOnly: true })
        }

        if (frontedObservedPromise && frontedKey && openingStillCurrent()) {
          observeFrontedRead(bot, generation, frontedKey, frontedTurn, refreshed, frontedObservedPromise, {
            requireClaim: true
          })
        }

        return refreshed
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
        const navigated = await openAndObserve(bot, generation, clickContext.intent, replaceGuard)

        if (!navigated || !replaceGuard.isCurrent()) {
          return navigated ?? null
        }

        host.clearSessionOpenConfirmation?.(navigated.openedId, holdScope)
        host.bindPerfTraceSession?.(clickContext.correlationId, navigated.openedId, null)
        $openBotChat.set({
          ...clickContext.claim,
          openedRegistryId: navigated.registryId,
          openedSessionId: navigated.openedId
        })
        ackBotChatUnread(bot, navigated.openedId, navigated.registryId, {
          authoritativeOnly: true,
          excludeSessionId: clickContext.fronted.storedSessionId
        })
        return navigated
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
        return null
      } finally {
        replaceGuard.dispose()
      }
    })
    .catch(() => null)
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
  const unreadKey = botUnreadKey(bot)
  const claim = key === unreadKey ? { key } : { key, unreadKey }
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
    // profile only once fronting succeeds, UNLESS any canonical identity still
    // carries an active/failed/redirected confirmation hold — in that case
    // `refreshOpenBotChat` acknowledges only after authoritative confirmation.
    const frontedHeld = [
      fronted.storedSessionId,
      fronted.registryId,
      botCanonicalSessionId(bot),
      bot.canonical_session?.id,
      bot.canonical_session?.resolved_id
    ].some(candidate => Boolean(candidate && host.hasSessionOpenConfirmationHold?.(candidate, holdScope)))

    if (!frontedHeld) {
      ackBotChatUnread(bot, fronted.storedSessionId, fronted.registryId)
    }
    $openBotChat.set({ ...claim, openedRegistryId: fronted.registryId, openedSessionId: fronted.storedSessionId })

    // Fronting is presentation-only: do NOT clear any active/failed
    // confirmation hold here — `refreshOpenBotChat` authoritatively validates
    // against the registry (with `writableTipProven`) and clears the hold ONLY
    // after confirmation succeeds. It also forces a resume so stale snapshots
    // pull the latest transcript (#99393) and navigates to any rotated tip.
    void refreshOpenBotChat(bot, {
      allowWhileBusy: true,
      clickContext: { claim, correlationId, fronted, frontedHeld, generation, intent, key, label, meta, startedAt }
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
    let keepNavGuardUntilObserved = false
    const paintUnreadKey = botUnreadKey(bot)
    const paintLiveTurn = liveTurns.get(paintUnreadKey)
    const paintWatermarkBefore = rosterWatermarks.get(paintUnreadKey)
    let paintObservedReady = false
    let paintObserved: Awaited<ReturnType<typeof readThrough>> | undefined
    const paintObservedPromise = readThrough(bot, Boolean(paintLiveTurn && !paintLiveTurn.polled))
      .then(result => {
        paintObservedReady = true
        paintObserved = result
        return result
      })
      .catch(() => {
        paintObservedReady = true
        paintObserved = undefined
        return undefined
      })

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

      ackBotChatUnread(bot, validated.openedId, validated.registryId, {
        authoritativeOnly: validated.redirected,
        excludeSessionId: validated.redirected ? paintedId : null
      })
      const openClaim = {
        ...claim,
        openedRegistryId: validated.registryId,
        openedSessionId: validated.openedId
      }
      $openBotChat.set(openClaim)
      // Once registry confirmation lands (especially after a lineage redirect),
      // retire any stale provisional preview id so focus returning to the old
      // preview cannot look like current target focus.
      navGuard.restrictAllowedIds([validated.registryId, validated.openedId])

      const confirmedIds = new Set(
        [validated.registryId, validated.openedId]
          .map(id => (typeof id === 'string' ? id.trim() : ''))
          .filter(Boolean)
      )

      const lateFocusStillMatchesTarget = (
        observedChat: CanonicalSession,
        { requirePositiveFocus = false }: { requirePositiveFocus?: boolean } = {}
      ): boolean => {
        const hasFocusAtom = Boolean(host.state.focusedStoredSessionId?.get)
        const currentFocused = String(host.state.focusedStoredSessionId?.get?.() ?? '').trim()

        if (requirePositiveFocus && hasFocusAtom && !currentFocused) {
          return false
        }

        if (currentFocused && !confirmedIds.has(currentFocused)) {
          return false
        }

        // When a stored session is focused and the SDK provides `focusedSessionOwner`,
        // fail closed if ownership is unresolved/ambiguous (`null`) or belongs to another bot.
        if (currentFocused && host.state.focusedSessionOwner && !isActivitySessionFocused(bot, observedChat)) {
          return false
        }

        return true
      }

      const applyPaintFirstObservation = (
        observed: Awaited<ReturnType<typeof readThrough>> | undefined
      ) => {
        if (!observed || observed.turn === 'unknown' || observed.tip !== validated.openedId) {
          return
        }

        if (observed.turn) {
          observePending(paintUnreadKey, { tip: observed.tip })
        } else {
          observeCanonical(paintUnreadKey, observed.chat)

          if (
            paintLiveTurn &&
            paintLiveTurn === liveTurns.get(paintUnreadKey) &&
            paintLiveTurn.root === validated.registryId
          ) {
            paintLiveTurn.polled = true
          }
        }
      }

      if (paintObservedReady) {
        if (
          openingStillCurrent() &&
          $openBotChat.get() === openClaim &&
          rosterWatermarks.get(paintUnreadKey) === paintWatermarkBefore &&
          liveTurns.get(paintUnreadKey) === paintLiveTurn &&
          (!paintObserved || lateFocusStillMatchesTarget(paintObserved.chat))
        ) {
          applyPaintFirstObservation(paintObserved)
        }
      } else {
        // Keep the navigation guard, exact-claim listener, and owner listener armed
        // until the deferred readThrough settles so any side-chat focus shift, hash
        // navigation, stale preview focus, owner bounce/ambiguity, or $openBotChat
        // release/reclaim without a generation bump monotonically prevents wiping
        // an unseen reply.
        keepNavGuardUntilObserved = true
        let claimLost = false
        const stopClaim = $openBotChat.listen(next => {
          if (next !== openClaim) {
            claimLost = true
          }
        })
        let ownerLost = false
        const stopOwner = host.state.focusedSessionOwner?.listen?.(next => {
          const currentFocused = String(host.state.focusedStoredSessionId?.get?.() ?? '').trim()
          if (currentFocused && !isOwnerFocusedOnBot(bot, next)) {
            ownerLost = true
          }
        })
        void paintObservedPromise
          .then(observed => {
            if (
              !claimLost &&
              !ownerLost &&
              openingStillCurrent() &&
              $openBotChat.get() === openClaim &&
              rosterWatermarks.get(paintUnreadKey) === paintWatermarkBefore &&
              liveTurns.get(paintUnreadKey) === paintLiveTurn &&
              (!observed || lateFocusStillMatchesTarget(observed.chat, { requirePositiveFocus: true }))
            ) {
              applyPaintFirstObservation(observed)
            }
          })
          .catch(() => undefined)
          .finally(() => {
            stopOwner?.()
            stopClaim()
            navGuard.dispose()
          })
      }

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
      if (!keepNavGuardUntilObserved) {
        navGuard.dispose()
      }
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
    const opened = await openAndObserve(bot, generation, intent, registryGuard)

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
        ...claim,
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
