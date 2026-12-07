/**
 * Shared HTTP transport policy for the Electron main process's Hermes REST
 * helpers (fetchJson / fetchPublicJson / downloadViaTokenToFile).
 *
 * Two concerns live here so they can be unit-tested without Electron:
 *
 * 1. Connection-pooled keep-alive agents. Opening a fresh TCP socket per call
 *    is what produced the burst-traffic ECONNRESET storms (#92976): the
 *    backend closes idle keep-alive sockets and the next write on a reused
 *    raw socket dies with 'socket hang up'. JSON calls and streaming
 *    downloads get SEPARATE pools so a handful of long-lived download
 *    streams can never starve the small, latency-sensitive JSON calls out of
 *    the socket pool.
 *
 * 2. A retry policy that is safe for non-idempotent verbs. A transient
 *    transport error does NOT mean the server didn't process the request —
 *    an ECONNRESET can arrive after the backend already handled a POST
 *    (created the session, submitted the prompt) and merely lost the socket
 *    before the response was read. Blindly retrying every verb double-submits.
 *
 *    The rule implemented by shouldRetryRequest():
 *      - Idempotent verbs (GET / HEAD / OPTIONS) retry on any transient
 *        transport error — replaying them is harmless by definition.
 *      - Non-idempotent verbs (POST / PUT / PATCH / DELETE) retry ONLY when
 *        the request provably never reached the server:
 *          a) connection-establishment failures (ECONNREFUSED, ENOTFOUND,
 *             EAI_AGAIN, EHOSTUNREACH, ENETUNREACH) — no connection means no
 *             request; or
 *          b) a transient error thrown before we started flushing the
 *             request (requestState.bodySent === false).
 *        Anything ambiguous — ECONNRESET / EPIPE / 'socket hang up' after
 *        the body went out — is NOT retried; the error surfaces to the
 *        caller. When in doubt, don't retry a non-idempotent request.
 */

import http from 'node:http'
import https from 'node:https'
import zlib from 'node:zlib'

/** Explicit wire byte ceiling for Electron JSON REST reads (64 MiB). */
const DEFAULT_MAX_WIRE_BYTES = 64 * 1024 * 1024
/** Explicit decoded byte ceiling for Electron JSON REST reads (128 MiB) — stops gzip/br bombs. */
const DEFAULT_MAX_DECODED_BYTES = 128 * 1024 * 1024
const MAX_CONTENT_ENCODING_LAYERS = 4

// JSON pool: many small concurrent calls (session lists, config, prompts).
const HTTP_JSON_AGENT = new http.Agent({ keepAlive: true, maxSockets: 50 })
const HTTPS_JSON_AGENT = new https.Agent({ keepAlive: true, maxSockets: 50 })

// Download pool: few long-lived streaming bodies. Isolated from the JSON pool
// so saturating it with large file downloads can't block interactive calls.
const HTTP_DOWNLOAD_AGENT = new http.Agent({ keepAlive: true, maxSockets: 8 })
const HTTPS_DOWNLOAD_AGENT = new https.Agent({ keepAlive: true, maxSockets: 8 })

// A keep-alive pool can hold a socket whose peer (an SSH forward channel)
// stalled mid-session: it stays open locally but never delivers, so the next
// reuse dies with 'socket hang up' or times out while the backend is healthy
// (#131765). A liveness confirmation asks for `freshSocket`: a one-shot,
// un-pooled agent, so the answer cannot come from a stale pool entry and the
// probe never queues behind bulk JSON traffic. Never use it for bulk calls.
function jsonAgentFor(protocol, freshSocket = false) {
  if (freshSocket) {
    return protocol === 'https:'
      ? new https.Agent({ keepAlive: false, maxSockets: 1 })
      : new http.Agent({ keepAlive: false, maxSockets: 1 })
  }

  return protocol === 'https:' ? HTTPS_JSON_AGENT : HTTP_JSON_AGENT
}

/** Per-call options of main.ts's fetchJsonForBackend. */
interface BackendFetchOptions {
  body?: unknown
  freshSocket?: boolean
  method?: string
  profileScoped?: boolean
  timeoutMs?: number
  upload?: unknown
}

function downloadAgentFor(protocol) {
  return protocol === 'https:' ? HTTPS_DOWNLOAD_AGENT : HTTP_DOWNLOAD_AGENT
}

// Close pooled sockets so lingering keep-alive connections can't hold the
// process open (or leak FDs) across quit. Wired to app 'will-quit' in main.ts.
function destroyKeepaliveAgents() {
  for (const agent of [HTTP_JSON_AGENT, HTTPS_JSON_AGENT, HTTP_DOWNLOAD_AGENT, HTTPS_DOWNLOAD_AGENT]) {
    agent.destroy()
  }
}

// Transient transport errors: retry MAY be safe (subject to verb gating).
const TRANSIENT_CODES = new Set([
  'ECONNRESET',
  'ECONNREFUSED',
  'EPIPE',
  'ETIMEDOUT',
  'EAI_AGAIN',
  'ENOTFOUND',
  'EHOSTUNREACH',
  'ENETUNREACH'
])

// Errors that prove the request never reached the server: the TCP connection
// (or name resolution) failed outright, so nothing was submitted.
const NEVER_SENT_CODES = new Set(['ECONNREFUSED', 'ENOTFOUND', 'EAI_AGAIN', 'EHOSTUNREACH', 'ENETUNREACH'])

const IDEMPOTENT_METHODS = new Set(['GET', 'HEAD', 'OPTIONS'])

function isIdempotentMethod(method) {
  return IDEMPOTENT_METHODS.has(String(method || 'GET').toUpperCase())
}

function isTransientTransportError(error) {
  if (!error) {
    return false
  }

  if (TRANSIENT_CODES.has(error.code)) {
    return true
  }

  const msg = String(error.message || '')

  return msg.includes('socket hang up') || msg.includes('read ECONNRESET')
}

/**
 * The verb-gated retry decision.
 *
 * @param error        the transport error from the failed attempt
 * @param method       HTTP verb of the request ('GET', 'POST', ...)
 * @param requestState per-attempt state; requestState.bodySent is set true by
 *                     the caller just BEFORE the first byte of the request is
 *                     flushed, so a `false` here proves nothing went out.
 */
function shouldRetryRequest(error, method, requestState: any = {}) {
  if (!isTransientTransportError(error)) {
    return false
  }

  if (isIdempotentMethod(method)) {
    return true
  }

  // Non-idempotent: only when the request provably never reached the server.
  if (NEVER_SENT_CODES.has(error && error.code)) {
    return true
  }

  if (requestState.bodySent === false) {
    return true
  }

  // Ambiguous (reset/hang-up after the body was flushed): the server may have
  // processed it. Surface the error rather than risk a double submit.
  return false
}

/**
 * Run `makeAttempt` with bounded retries under the policy above.
 *
 * `makeAttempt(requestState)` must return a Promise and should set
 * `requestState.bodySent = true` immediately before flushing the request
 * (before the first req.write()/req.end()). Each attempt gets a fresh state
 * object initialized to { bodySent: false }.
 */
async function withRetry(makeAttempt, options: any = {}) {
  const method = String(options.method || 'GET').toUpperCase()
  const maxRetries = Number.isInteger(options.maxRetries) ? options.maxRetries : 2

  const delayFn =
    options.delayFn || (attempt => new Promise(r => setTimeout(r, Math.min(200 * Math.pow(2, attempt), 2000))))

  let lastError

  for (let attempt = 0; attempt <= maxRetries; attempt++) {
    const requestState = { bodySent: false }

    try {
      return await makeAttempt(requestState)
    } catch (error) {
      lastError = error

      if (attempt < maxRetries && shouldRetryRequest(error, method, requestState)) {
        await delayFn(attempt)

        continue
      }

      throw error
    }
  }

  throw lastError
}

/** The slice of a `ClientRequest` a wall-clock deadline needs. */
interface DeadlineRequest {
  destroy(error?: Error): void
}

interface RequestSettlers<T> {
  reject(error: unknown): void
  resolve(value: T): void
}

/**
 * Give one request a wall-clock deadline and settle its promise at most once.
 *
 * `req.setTimeout(timeoutMs)` only starts once the agent hands the request a
 * socket: with the shared 50-socket JSON pool stalled behind unresponsive
 * peers, a QUEUED request never arms that idle timer and waits forever — a hung
 * gateway froze every caller (#HADESK-916). This timer starts at issue time,
 * destroys the request (which also drops it from the agent's queue) and rejects
 * directly: a queued request that never reached a socket does not reliably emit
 * 'error' when destroyed.
 *
 * The deadline, the response and a transport error all race, so the returned
 * pair settles once and clears the timer on the winner; a destroyed request's
 * later 'error' is swallowed.
 */
function withRequestDeadline<T>(
  req: DeadlineRequest,
  timeoutMs: number,
  resolve: (value: T) => void,
  reject: (error: unknown) => void
): RequestSettlers<T> {
  let settled = false
  let timer: ReturnType<typeof setTimeout> | null = null

  const settle =
    <V>(fn: (value: V) => void) =>
    (value: V) => {
      if (settled) {
        return
      }

      settled = true

      if (timer !== null) {
        clearTimeout(timer)
        timer = null
      }

      fn(value)
    }

  const fail = settle(reject)

  timer = setTimeout(() => {
    // Worded "connecting" on purpose: isCloudColdStart reads this exact prefix
    // off the IPC-crossed message to park a sleeping Cloud machine instead of
    // reporting a failed dial (cloud-cold-start.ts).
    const error = new Error(`Timed out connecting to Hermes backend after ${timeoutMs}ms`)

    req.destroy(error)
    fail(error)
  }, timeoutMs)
  timer.unref?.()

  return { reject: fail, resolve: settle(resolve) }
}

/**
 * The one error shape the REST helpers throw for an HTTP >= 400 response.
 *
 * `statusCode` is the structured contract every downstream classifier reads —
 * isGatewayAuthRejection (401/403 → reauth, never retried), isServerSideHttpError
 * (502/503/504 → Cloud-down), ensureNativeAccessToken's dead-refresh-token
 * check — and the "<status>: <body>" message keeps the legacy prefix readers
 * working. fetchJson used to build a bare Error here, so a native-bearer 401
 * reached the boot path as an anonymous transport failure: it was retried,
 * then classified as transient, and the renderer's boot-retry loop flickered
 * the Sign in overlay away (#95701). Shared by fetchJson, fetchPublicJson and
 * the OAuth-session fetch so the three paths cannot drift apart again.
 */
function httpStatusError(statusCode, text, statusMessage?) {
  const status = Number.isInteger(statusCode) && statusCode > 0 ? statusCode : 500
  const detail = String(text || statusMessage || '')
  const error: any = new Error(`${status}: ${detail}`)
  error.statusCode = status

  return error
}

/** Read side of httpStatusError: the HTTP status an error carries, NaN when it carries none. */
function readStatusCode(error: unknown): number {
  return Number(error && typeof error === 'object' ? (error as { statusCode?: unknown }).statusCode : NaN)
}

/**
 * The structured JSON body an httpStatusError carries after its "<status>: "
 * prefix, or null when the body was not a JSON object. NAS answers
 * `{ error: "<code>", ... }` on 4xx, and every reader of that code (the 409
 * org picker, the stale-team fallback) must parse the prefix the same way.
 */
function readJsonErrorBody(error: unknown): null | Record<string, unknown> {
  const message = error instanceof Error ? error.message : ''
  const start = message.indexOf('{')

  if (start < 0) {
    return null
  }

  try {
    const parsed: unknown = JSON.parse(message.slice(start))

    return parsed && typeof parsed === 'object' && !Array.isArray(parsed) ? (parsed as Record<string, unknown>) : null
  } catch {
    return null
  }
}

/**
 * Error for a JSON endpoint that did not answer JSON. A 2xx HTML body is the
 * SPA index.html for an unregistered /api path, and downstream capability
 * probes (isMissingHealthEndpointError, gateway-rpc) key on the "endpoint is
 * likely missing" wording. A 3xx (callers never follow redirects, whatever
 * the body) is the request being bounced elsewhere: an access proxy sending
 * it to its login page, or a scheme / trailing-slash redirect when the saved
 * URL is off by that much — so it must neither carry that wording nor blame
 * the backend, and it names the Location when the server sent one.
 */
function htmlResponseError(url: string, statusCode: unknown, location?: unknown) {
  const status = Number(statusCode)

  if (status >= 300 && status < 400) {
    const target = typeof location === 'string' && location.trim() ? location.trim() : null

    const hint = isSchemeOrSlashRedirect(url, target)
      ? 'The saved gateway URL differs from the server by scheme or trailing slash; update it to match.'
      : 'This is usually an authentication proxy in front of the gateway; check the saved token and extra gateway headers.'

    return new Error(
      `Expected JSON from ${url} but the request was redirected (status ${statusCode})${target ? ` to ${target}` : ''}. ${hint}`
    )
  }

  return new Error(
    `Expected JSON from ${url} but got HTML (status ${statusCode}). The endpoint is likely missing on the Hermes backend.`
  )
}

function isSchemeOrSlashRedirect(requestUrl: string, location: null | string): boolean {
  if (!location) {
    return false
  }

  try {
    const from = new URL(requestUrl)
    const to = new URL(location, requestUrl)
    const strip = (value: string) => value.replace(/\/+$/, '')

    return (
      from.host === to.host &&
      from.search === to.search &&
      (from.protocol !== to.protocol || from.pathname !== to.pathname) &&
      strip(from.pathname) === strip(to.pathname)
    )
  } catch {
    return false
  }
}

/**
 * Add `'Accept-Encoding': 'gzip, deflate, br'` by default so Electron's Node
 * `http.request` negotiates WAN compression with the backend, while honoring
 * any explicit caller-provided `Accept-Encoding` header regardless of casing.
 */
function withDefaultAcceptEncoding(headers: Record<string, string | undefined>): Record<string, string | undefined> {
  for (const key of Object.keys(headers)) {
    if (key.toLowerCase() === 'accept-encoding' && headers[key] !== undefined) {
      return headers
    }
  }

  return {
    ...headers,
    'Accept-Encoding': 'gzip'
  }
}

export interface DecodeHttpResponseOptions {
  maxDecodedBytes?: number
  maxWireBytes?: number
}

function parseContentEncodings(contentEncoding: string | string[] | undefined): string[] {
  if (!contentEncoding) {
    return []
  }

  const raw = Array.isArray(contentEncoding) ? contentEncoding.join(',') : contentEncoding

  return raw
    .split(',')
    .map(token => token.trim().toLowerCase())
    .filter(token => token.length > 0 && token !== 'identity')
}

function createDecompressorForCoding(coding: string, maxDecodedBytes: number): zlib.Gunzip | zlib.Inflate | zlib.BrotliDecompress {
  if (coding === 'gzip' || coding === 'x-gzip') {
    return zlib.createGunzip({ maxOutputLength: maxDecodedBytes })
  }

  if (coding === 'deflate') {
    return zlib.createInflate({ maxOutputLength: maxDecodedBytes })
  }

  if (coding === 'br') {
    return zlib.createBrotliDecompress({ maxOutputLength: maxDecodedBytes })
  }

  throw new Error(`Unsupported Content-Encoding: ${coding}`)
}

function decompressSingleLayer(input: Buffer, coding: string, maxDecodedBytes: number): Promise<Buffer> {
  return new Promise<Buffer>((resolve, reject) => {
    let stream: zlib.Gunzip | zlib.Inflate | zlib.BrotliDecompress

    try {
      stream = createDecompressorForCoding(coding, maxDecodedBytes)
    } catch (error) {
      reject(error)

      return
    }

    const out: Buffer[] = []
    let decodedBytes = 0
    let settled = false

    const fail = (error: Error) => {
      if (settled) {
        return
      }

      settled = true

      try {
        stream.destroy()
      } catch {
        // already destroyed
      }

      reject(error)
    }

    stream.on('data', (chunk: Buffer) => {
      if (settled) {
        return
      }

      decodedBytes += chunk.length

      if (decodedBytes > maxDecodedBytes) {
        fail(new Error(`Decoded response body exceeded limit of ${maxDecodedBytes} bytes`))

        return
      }

      out.push(chunk)
    })

    stream.on('error', (err: Error & { code?: string }) => {
      const code = err?.code

      if (code === 'ERR_BUFFER_TOO_LARGE' || /Cannot create a Buffer larger than|output length/i.test(err.message)) {
        fail(new Error(`Decoded response body exceeded limit of ${maxDecodedBytes} bytes`))

        return
      }

      fail(new Error(`Failed to decompress ${coding} response: ${err.message}`))
    })

    stream.on('end', () => {
      if (settled) {
        return
      }

      settled = true
      resolve(out.length === 1 ? out[0] : Buffer.concat(out))
    })

    stream.end(input)
  })
}

/**
 * Decode an HTTP response payload into UTF-8 text with strict safety bounds:
 * - enforces explicit wire (`maxWireBytes`, default 64 MiB) and decoded
 *   (`maxDecodedBytes`, default 128 MiB) ceilings to defeat decompression bombs;
 * - decodes stacked `Content-Encoding` codings in reverse order (RFC 9110 §8.4);
 * - supports `gzip` / `x-gzip`, `deflate`, `br`, and `identity`, and explicitly
 *   rejects unsupported codings instead of silently returning compressed gibberish.
 */
async function decodeHttpResponseBody(
  chunks: readonly Buffer[],
  contentEncoding: string | string[] | undefined,
  options: DecodeHttpResponseOptions = {}
): Promise<string> {
  const maxWireBytes = options.maxWireBytes ?? DEFAULT_MAX_WIRE_BYTES
  const maxDecodedBytes = options.maxDecodedBytes ?? DEFAULT_MAX_DECODED_BYTES

  let wireBytes = 0

  for (const chunk of chunks) {
    wireBytes += chunk.length

    if (wireBytes > maxWireBytes) {
      throw new Error(`Response body exceeded wire limit of ${maxWireBytes} bytes`)
    }
  }

  const codings = parseContentEncodings(contentEncoding)

  if (codings.length > MAX_CONTENT_ENCODING_LAYERS) {
    throw new Error(`Unsupported Content-Encoding depth (${codings.length} layers)`)
  }

  for (const coding of codings) {
    if (coding !== 'gzip' && coding !== 'x-gzip' && coding !== 'deflate' && coding !== 'br') {
      throw new Error(`Unsupported Content-Encoding: ${coding}`)
    }
  }

  const raw = chunks.length === 0 ? Buffer.alloc(0) : chunks.length === 1 ? chunks[0] : Buffer.concat(chunks)

  if (raw.length === 0) {
    return ''
  }

  if (codings.length === 0) {
    if (raw.length > maxDecodedBytes) {
      throw new Error(`Decoded response body exceeded limit of ${maxDecodedBytes} bytes`)
    }

    return raw.toString('utf8')
  }

  // RFC 9110 §8.4: codings are listed in the order applied, so decode in reverse.
  let current = raw

  for (let i = codings.length - 1; i >= 0; i -= 1) {
    current = await decompressSingleLayer(current, codings[i], maxDecodedBytes)
  }

  return current.toString('utf8')
}

/**
 * Shared safe response reader for both `fetchJson` and `fetchPublicJson`.
 * Enforces wire & decoded byte ceilings, decodes stacked encodings safely,
 * and ALWAYS preserves HTTP status codes on 4xx/5xx responses even when body
 * decompression fails (e.g. a proxy returning HTTP 500 with corrupt gzip).
 */
function httpStatusErrorWithRetryAfter(
  statusCode: number | undefined,
  body: string,
  statusMessage?: string,
  retryAfter?: string | string[]
): Error {
  const error = httpStatusError(statusCode, body, statusMessage)
  const rawRetryAfter = Array.isArray(retryAfter) ? retryAfter[0] : retryAfter

  // Rate-limit answers (portal §5 429) say when to come back.
  if (rawRetryAfter) {
    ;(error as Error & { retryAfter?: string }).retryAfter = String(rawRetryAfter)
  }

  return error
}

function readHttpJsonResponse(
  res: http.IncomingMessage,
  url: string,
  options: DecodeHttpResponseOptions = {}
): Promise<unknown> {
  const maxWireBytes = options.maxWireBytes ?? DEFAULT_MAX_WIRE_BYTES
  const maxDecodedBytes = options.maxDecodedBytes ?? DEFAULT_MAX_DECODED_BYTES

  return new Promise((resolve, reject) => {
    const chunks: Buffer[] = []
    let wireBytes = 0
    let settled = false

    const rejectOnce = (error: unknown) => {
      if (settled) {
        return
      }

      settled = true
      reject(error)
    }

    const resolveOnce = (value: unknown) => {
      if (settled) {
        return
      }

      settled = true
      resolve(value)
    }

    res.on('error', (err: Error) => {
      const status = res.statusCode || 0

      if (status >= 400) {
        const detail = err instanceof Error ? err.message : String(err)
        rejectOnce(httpStatusErrorWithRetryAfter(status, detail, res.statusMessage, res.headers['retry-after']))

        return
      }

      rejectOnce(err)
    })

    res.on('data', (chunk: Buffer | string) => {
      if (settled) {
        return
      }

      const buf = Buffer.isBuffer(chunk) ? chunk : Buffer.from(chunk)
      wireBytes += buf.length

      if (wireBytes > maxWireBytes) {
        const msg = `Response body exceeded wire limit of ${maxWireBytes} bytes`
        const status = res.statusCode || 0

        try {
          res.destroy()
        } catch {
          // already destroyed
        }

        if (status >= 400) {
          rejectOnce(httpStatusErrorWithRetryAfter(status, msg, res.statusMessage, res.headers['retry-after']))
        } else {
          rejectOnce(new Error(msg))
        }

        return
      }

      chunks.push(buf)
    })

    res.on('end', () => {
      if (settled) {
        return
      }

      decodeHttpResponseBody(chunks, res.headers['content-encoding'], { maxDecodedBytes, maxWireBytes })
        .then(text => {
          if ((res.statusCode || 500) >= 400) {
            rejectOnce(
              httpStatusErrorWithRetryAfter(res.statusCode, text, res.statusMessage, res.headers['retry-after'])
            )

            return
          }

          // http.request never follows redirects, so any 3xx -- with an HTML
          // login page, an empty body, whatever -- is the request bouncing
          // off a proxy or a scheme/slash mismatch, never JSON.
          if ((res.statusCode ?? 0) >= 300) {
            rejectOnce(htmlResponseError(url, res.statusCode ?? 0, res.headers.location))

            return
          }

          if (!text) {
            resolveOnce(null)

            return
          }

          // A 2xx response whose body is HTML means the request fell through
          // to the SPA index.html (e.g. an unregistered /api path).
          const looksHtml = /^\s*<(?:!doctype|html)/i.test(text)
          const contentType = String(res.headers['content-type'] || '')

          if (looksHtml || contentType.includes('text/html')) {
            rejectOnce(htmlResponseError(url, res.statusCode))

            return
          }

          try {
            resolveOnce(JSON.parse(text))
          } catch {
            rejectOnce(new Error(`Invalid JSON from ${url} (status ${res.statusCode}): ${text.slice(0, 200)}`))
          }
        })
        .catch(err => {
          // Preserve HTTP 4xx/5xx status codes even when body decompression fails
          // so auth (401/403) and server error (5xx) classifiers still work.
          const status = res.statusCode || 0

          if (status >= 400) {
            const detail = err instanceof Error ? err.message : String(err)
            rejectOnce(httpStatusErrorWithRetryAfter(status, detail, res.statusMessage, res.headers['retry-after']))

            return
          }

          rejectOnce(err)
        })
    })
  })
}

export type { BackendFetchOptions }

export {
  decodeHttpResponseBody,
  DEFAULT_MAX_DECODED_BYTES,
  DEFAULT_MAX_WIRE_BYTES,
  destroyKeepaliveAgents,
  downloadAgentFor,
  htmlResponseError,
  httpStatusError,
  isIdempotentMethod,
  isTransientTransportError,
  jsonAgentFor,
  readHttpJsonResponse,
  readJsonErrorBody,
  readStatusCode,
  shouldRetryRequest,
  withDefaultAcceptEncoding,
  withRequestDeadline,
  withRetry
}
