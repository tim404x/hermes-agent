/**
 * Main-process caches keyed by connection id.
 *
 * Every entry here answers "what is at connection <id>", so it is only valid while that id keeps
 * pointing at the same machine. Two lifecycle events break that: removing a connection (ids are
 * recycled label slugs — `connectionIdForLabel` suffixes only against CURRENTLY taken ids, so
 * re-adding "Mac mini" gets `mac-mini` back) and editing its dial material (same id, new host).
 * Neither used to evict, and `shouldRetrySshInventory` never retries a cached success, so the old
 * machine's profile list stayed authoritative for the rest of the app session.
 *
 * They live in one module so that invariant has somewhere to be stated — and tested — instead of
 * being three loose `Map`s in main.ts.
 */

/** Last known profile list per ssh connection (reused so switching back to local doesn't empty Bot Mode). */
export const sshRosterCache = new Map<string, string[]>()

/** When the ssh inventory probe last ran, for the retry backoff. */
export const sshInventoryAttemptedAt = new Map<string, number>()

/**
 * Stable backend identity per connection (the `install_id` its /api/status reports; absent on
 * older backends). TTL-cached because enumeration runs on the ~5s Bot Mode roster poll.
 */
export const connectionInstallIds = new Map<string, { id?: string; ts: number }>()

/** The newest ssh read per connection. Forgotten with the other caches when the id names another machine. */
const sshReads = new Map<string, symbol>()

/** Start an ssh read, before the machine is dialled. The answer tells whether its result still counts: the
 *  connection was neither pointed elsewhere nor read again since. */
export function startSshRead(connectionId: string): () => boolean {
  const token = Symbol(connectionId)
  sshReads.set(connectionId, token)

  return () => sshReads.get(connectionId) === token
}

/**
 * Read an ssh machine's agents over an open session, and `announce` when they are new or different: a roster
 * asked for while this read ran was answered with the placeholder agent, and nothing else would ask again.
 */
export async function readSshInventory(
  connectionId: string,
  read: {
    isCurrent: () => boolean
    profiles: () => Promise<string[]>
    installId: () => Promise<string | undefined>
    announce: () => void
  }
): Promise<void> {
  const profiles = await read.profiles()

  if (!read.isCurrent()) {
    return
  }

  let identity: { id?: string; ts: number } | undefined

  try {
    // Backend identity, on the session we already have open: without it an ssh connection has no
    // install id at all, so two addresses for one machine never collapse into one roster row
    // (#88828 wired this for remote/local only, through /api/status).
    identity = { id: await read.installId(), ts: Date.now() }
  } finally {
    // Publish together after the final await. Even a temporary success suppresses retries.
    if (read.isCurrent()) {
      if (identity) connectionInstallIds.set(connectionId, identity)
      if (profiles.length > 0) {
        const known = sshRosterCache.get(connectionId)
        sshRosterCache.set(connectionId, profiles)
        if (known?.join('\n') !== profiles.join('\n')) read.announce()
      }
    }
  }
}

/** Last logged roster failure per connection, so repeat polls do not spam the log. */
export const rosterSourceErrors = new Map<string, string>()

const CONNECTION_SCOPED_CACHES: Map<string, unknown>[] = [
  sshRosterCache,
  sshInventoryAttemptedAt,
  connectionInstallIds,
  rosterSourceErrors,
  sshReads
]

/** Monotonic per-connection cache eviction generation so in-flight SSH probes
 *  started before a connection was removed or re-pointed never write stale
 *  profiles/installId back onto the recycled/updated connection id. */
const connectionCacheGenerations = new Map<string, number>()

export function connectionCacheGeneration(connectionId: string): number {
  const id = String(connectionId || '')

  return id ? (connectionCacheGenerations.get(id) ?? 0) : 0
}

export interface SshProbeTargetIdentity {
  host?: string
  id: string
  keyPath?: string
  kind: string
  port?: null | number
  remoteHermesPath?: string
  user?: string
}

/** True when `before` and `after` still name the same SSH target machine. */
export function sameSshProbeTarget(
  before: SshProbeTargetIdentity | null | undefined,
  after: SshProbeTargetIdentity | null | undefined
): boolean {
  if (!before || !after) {
    return false
  }

  return (
    before.id === after.id &&
    before.kind === 'ssh' &&
    after.kind === 'ssh' &&
    (before.host ?? '') === (after.host ?? '') &&
    (before.user ?? '') === (after.user ?? '') &&
    (before.port ?? null) === (after.port ?? null) &&
    (before.keyPath ?? '') === (after.keyPath ?? '') &&
    (before.remoteHermesPath ?? '') === (after.remoteHermesPath ?? '')
  )
}

export interface CommitSshProbeInventoryArgs {
  capturedCacheGeneration: number
  capturedConnGeneration: number
  connection: SshProbeTargetIdentity
  currentCacheGeneration: number
  currentConnection: SshProbeTargetIdentity | null | undefined
  installId?: string
  now?: number
  profiles: string[]
}

/** Commit an SSH inventory probe's `profiles` and `installId` ONLY if the
 *  roster cache generation, per-connection cache generation, and registry
 *  connection target STILL match what was captured before the probe started.
 *  Returns true if committed, false if discarded as stale. */
export function commitSshProbeInventory({
  capturedCacheGeneration,
  capturedConnGeneration,
  connection,
  currentCacheGeneration,
  currentConnection,
  installId,
  now = Date.now(),
  profiles
}: CommitSshProbeInventoryArgs): boolean {
  if (
    currentCacheGeneration !== capturedCacheGeneration ||
    connectionCacheGeneration(connection.id) !== capturedConnGeneration ||
    !sameSshProbeTarget(connection, currentConnection)
  ) {
    return false
  }

  if (profiles.length > 0) {
    sshRosterCache.set(connection.id, profiles)
  }

  connectionInstallIds.set(connection.id, {
    id: installId,
    ts: now
  })

  return true
}

/**
 * Forget everything cached about a connection id. Call whenever that id stops naming the machine
 * it named — it is removed, or its dial material changes — so the next probe re-learns from the
 * live target instead of serving the previous one.
 */
export function evictConnectionCaches(connectionId: string): void {
  const id = String(connectionId || '')

  if (!id) {
    return
  }

  connectionCacheGenerations.set(id, (connectionCacheGenerations.get(id) ?? 0) + 1)

  for (const cache of CONNECTION_SCOPED_CACHES) {
    cache.delete(id)
  }

  for (const listener of evictionListeners) {
    listener(id)
  }
}

const evictionListeners = new Set<(connectionId: string) => void>()

/** State kept outside this module that is also about "the machine at <id>" (a user's per-agent settings). */
export function onConnectionEvicted(listener: (connectionId: string) => void): () => void {
  evictionListeners.add(listener)

  return () => evictionListeners.delete(listener)
}
