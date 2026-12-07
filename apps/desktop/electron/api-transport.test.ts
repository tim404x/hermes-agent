/**
 * Unit + live-transport tests for the Electron main process's Hermes REST
 * retry policy (#92976 / PR #92977 salvage).
 *
 * The live tests run REAL node http servers that misbehave the way the
 * reported backend does (closing sockets under burst keep-alive traffic) and
 * prove two things end to end:
 *
 *  - idempotent GETs that die with ECONNRESET are retried and succeed, where
 *    a single bare attempt (pre-PR behavior) surfaces the raw reset;
 *  - a POST whose socket is reset AFTER the server processed it is NOT
 *    retried: the server-side hit counter stays at 1 and the error surfaces.
 */
import { EventEmitter } from 'node:events'
import http from 'node:http'
import type { AddressInfo } from 'node:net'
import zlib from 'node:zlib'

import { afterAll, describe, expect, it, vi } from 'vitest'

import {
  ACCEPT_ENCODING_JSON,
  decodeHttpResponseBody,
  readHttpJsonResponse,
  withDefaultAcceptEncoding,
  conditionalCacheScope,
  ConditionalJsonCache,
  decodeResponseBody,
  destroyKeepaliveAgents,
  htmlResponseError,
  httpStatusError,
  isIdempotentMethod,
  isTransientTransportError,
  jsonAgentFor,
  type JsonCacheValue,
  prepareConditionalHeaders,
  readStatusCode,
  resolveNotModified,
  shouldRetryRequest,
  wantsCompressedJson,
  wireJsonHttpResponse,
  withConditionalConflictRetry,
  withRequestDeadline,
  withRetry
} from './api-transport'

function errWithCode(code: string, message = code): NodeJS.ErrnoException {
  const e: NodeJS.ErrnoException = new Error(message)
  e.code = code

  return e
}

afterAll(() => {
  destroyKeepaliveAgents()
})

describe('isTransientTransportError', () => {
  it('accepts transient socket-level codes and messages', () => {
    for (const code of ['ECONNRESET', 'ECONNREFUSED', 'EPIPE', 'ETIMEDOUT', 'ENOTFOUND', 'EAI_AGAIN']) {
      expect(isTransientTransportError(errWithCode(code))).toBe(true)
    }

    expect(isTransientTransportError(new Error('socket hang up'))).toBe(true)
    expect(isTransientTransportError(new Error('read ECONNRESET'))).toBe(true)
  })

  it('rejects non-transport errors', () => {
    expect(isTransientTransportError(new Error('404: not found'))).toBe(false)
    expect(isTransientTransportError(new Error('Invalid JSON from http://x'))).toBe(false)
    expect(isTransientTransportError(null)).toBe(false)
    expect(isTransientTransportError(undefined)).toBe(false)
  })
})

describe('isIdempotentMethod', () => {
  it.each([
    ['GET', true],
    ['get', true],
    ['HEAD', true],
    ['OPTIONS', true],
    ['POST', false],
    ['PUT', false],
    ['PATCH', false],
    ['DELETE', false],
    [undefined, true] // node http defaults omitted method to GET
  ])('%s -> %s', (method, expected) => {
    expect(isIdempotentMethod(method)).toBe(expected)
  })
})

describe('shouldRetryRequest truth table', () => {
  const reset = () => errWithCode('ECONNRESET', 'read ECONNRESET')
  const refused = () => errWithCode('ECONNREFUSED', 'connect ECONNREFUSED 127.0.0.1:1')
  const hangUp = () => new Error('socket hang up')

  it('GET: retries any transient error regardless of body state', () => {
    expect(shouldRetryRequest(reset(), 'GET', { bodySent: true })).toBe(true)
    expect(shouldRetryRequest(reset(), 'GET', { bodySent: false })).toBe(true)
    expect(shouldRetryRequest(hangUp(), 'HEAD', { bodySent: true })).toBe(true)
  })

  it('GET: never retries non-transport errors (HTTP 4xx/5xx surfaced as Error)', () => {
    expect(shouldRetryRequest(new Error('500: boom'), 'GET', { bodySent: true })).toBe(false)
  })

  it('POST: retries when the connection provably never happened', () => {
    expect(shouldRetryRequest(refused(), 'POST', { bodySent: false })).toBe(true)
    expect(shouldRetryRequest(refused(), 'POST', { bodySent: true })).toBe(true) // refused == nothing sent
    expect(shouldRetryRequest(errWithCode('ENOTFOUND'), 'PUT', { bodySent: false })).toBe(true)
  })

  it('POST: retries transient errors thrown before the body was flushed', () => {
    expect(shouldRetryRequest(reset(), 'POST', { bodySent: false })).toBe(true)
    expect(shouldRetryRequest(hangUp(), 'DELETE', { bodySent: false })).toBe(true)
  })

  it('POST: does NOT retry ambiguous resets after the body went out', () => {
    expect(shouldRetryRequest(reset(), 'POST', { bodySent: true })).toBe(false)
    expect(shouldRetryRequest(hangUp(), 'POST', { bodySent: true })).toBe(false)
    expect(shouldRetryRequest(errWithCode('EPIPE'), 'PUT', { bodySent: true })).toBe(false)
    expect(shouldRetryRequest(errWithCode('ETIMEDOUT'), 'DELETE', { bodySent: true })).toBe(false)
  })

  it('POST: conservative when request state is unknown', () => {
    // No bodySent flag at all — treat as "may have been sent", don't retry.
    expect(shouldRetryRequest(reset(), 'POST', {})).toBe(false)
    expect(shouldRetryRequest(reset(), 'POST')).toBe(false)
  })
})

describe('withRetry', () => {
  const noDelay = { delayFn: () => Promise.resolve() }

  it('retries a GET through transient failures and resolves', async () => {
    let attempts = 0

    const result = await withRetry(
      () => {
        attempts += 1

        if (attempts < 3) {
          return Promise.reject(errWithCode('ECONNRESET'))
        }

        return Promise.resolve('ok')
      },
      { method: 'GET', ...noDelay }
    )

    expect(result).toBe('ok')
    expect(attempts).toBe(3)
  })

  it('gives each attempt a fresh requestState', async () => {
    const seen: boolean[] = []
    let attempts = 0
    await withRetry(
      (state: any) => {
        seen.push(state.bodySent)
        state.bodySent = true
        attempts += 1

        if (attempts < 2) {
          return Promise.reject(errWithCode('ECONNREFUSED'))
        }

        return Promise.resolve(null)
      },
      { method: 'POST', ...noDelay }
    )
    expect(seen).toEqual([false, false])
  })

  it('does not retry a POST that failed after the body was flushed', async () => {
    let attempts = 0
    await expect(
      withRetry(
        (state: any) => {
          attempts += 1
          state.bodySent = true

          return Promise.reject(errWithCode('ECONNRESET', 'read ECONNRESET'))
        },
        { method: 'POST', ...noDelay }
      )
    ).rejects.toThrow('read ECONNRESET')
    expect(attempts).toBe(1)
  })

  it('retries a POST on ECONNREFUSED (never reached the server)', async () => {
    let attempts = 0
    await expect(
      withRetry(
        () => {
          attempts += 1

          return Promise.reject(errWithCode('ECONNREFUSED'))
        },
        { method: 'POST', maxRetries: 2, ...noDelay }
      )
    ).rejects.toThrow('ECONNREFUSED')
    expect(attempts).toBe(3)
  })

  it('bounds retries at maxRetries even for GET', async () => {
    let attempts = 0
    await expect(
      withRetry(
        () => {
          attempts += 1

          return Promise.reject(errWithCode('ECONNRESET'))
        },
        { method: 'GET', maxRetries: 2, ...noDelay }
      )
    ).rejects.toThrow()
    expect(attempts).toBe(3)
  })

  it('never retries non-transient errors', async () => {
    let attempts = 0
    await expect(
      withRetry(
        () => {
          attempts += 1

          return Promise.reject(new Error('500: internal'))
        },
        { method: 'GET', ...noDelay }
      )
    ).rejects.toThrow('500')
    expect(attempts).toBe(1)
  })
})

// ---------------------------------------------------------------------------
// LIVE transport tests against real misbehaving HTTP servers.
// ---------------------------------------------------------------------------

/** Minimal single-attempt GET mirroring the pre-PR fetchJson (no retry). */
function bareJsonGet(url: string): Promise<any> {
  return new Promise((resolve, reject) => {
    const req = http.request(new URL(url), { agent: jsonAgentFor('http:'), method: 'GET' }, res => {
      const chunks: Buffer[] = []
      res.on('error', reject)
      res.on('data', c => chunks.push(c))
      res.on('end', () => resolve(JSON.parse(Buffer.concat(chunks).toString('utf8'))))
    })

    req.on('error', reject)
    req.end()
  })
}

/** The head behavior: same request under the verb-gated retry policy. */
function retriedJsonGet(url: string): Promise<any> {
  return withRetry(() => bareJsonGet(url), { method: 'GET', delayFn: () => Promise.resolve() })
}

function listen(server: http.Server): Promise<string> {
  return new Promise(resolve => {
    server.listen(0, '127.0.0.1', () => {
      resolve(`http://127.0.0.1:${(server.address() as AddressInfo).port}`)
    })
  })
}

describe('live: GET burst against a server that resets keep-alive sockets', () => {
  it('bare attempts fail with ECONNRESET/hang-up; retried GETs all succeed', async () => {
    // Deterministic misbehavior: every other request gets its socket
    // destroyed instead of a response — the observable client-side effect of
    // a backend killing idle keep-alive sockets mid-burst.
    let hits = 0

    const server = http.createServer((req, res) => {
      hits += 1

      if (hits % 2 === 1) {
        req.socket.destroy()

        return
      }

      res.setHeader('content-type', 'application/json')
      res.end(JSON.stringify({ n: hits }))
    })

    const base = await listen(server)

    try {
      // BASE (pre-PR, single attempt): the burst surfaces raw transport errors.
      let baseFailures = 0

      for (let i = 0; i < 6; i++) {
        try {
          await bareJsonGet(`${base}/api/sessions`)
        } catch (error: any) {
          baseFailures += 1
          expect(isTransientTransportError(error)).toBe(true)
        }
      }

      expect(baseFailures).toBeGreaterThan(0)

      // HEAD (retry policy): the same burst fully succeeds. Sequential so the
      // server's alternating destroy/respond pattern is deterministic per
      // request (first attempt reset, retry served).
      for (let i = 0; i < 6; i++) {
        const r = await retriedJsonGet(`${base}/api/sessions`)
        expect(r).toHaveProperty('n')
      }
    } finally {
      server.close()
    }
  }, 20_000)
})

describe('live: liveness probe past a stalled keep-alive socket (#131765)', () => {
  it('a freshSocket agent reaches the healthy server a stalled pooled socket cannot', async () => {
    // An SSH forward channel that stalls mid-session: the socket stays open
    // but never answers again. Fresh connections are served normally.
    const seen = new Set<unknown>()

    const server = http.createServer((req, res) => {
      if (seen.has(req.socket)) {
        return
      }

      seen.add(req.socket)
      res.setHeader('content-type', 'application/json')
      res.end(JSON.stringify({ sockets: seen.size }))
    })

    const base = await listen(server)

    const probe = (agent: http.Agent) =>
      new Promise((resolve, reject) => {
        const req = http.get(new URL(`${base}/api/health`), { agent }, res => {
          const chunks: Buffer[] = []
          res.on('data', c => chunks.push(c))
          res.on('end', () => resolve(JSON.parse(Buffer.concat(chunks).toString('utf8'))))
        })

        req.on('error', reject)
        req.setTimeout(1_000, () => req.destroy(new Error('probe timed out')))
      })

    try {
      // Warm the shared pool: this socket now sits idle in it, stalled.
      await expect(bareJsonGet(`${base}/api/sessions`)).resolves.toEqual({ sockets: 1 })
      await expect(probe(jsonAgentFor('http:', true))).resolves.toEqual({ sockets: 2 })
    } finally {
      server.closeAllConnections()
      server.close()
    }
  }, 10_000)
})

describe('live: POST reset after server-side processing', () => {
  it('does not double-submit: server hit count stays 1, error surfaces', async () => {
    // The server fully receives and "processes" the POST (counter increments),
    // then RSTs the socket before responding — the dangerous ambiguous case.
    let posts = 0

    const server = http.createServer((req, res) => {
      const chunks: Buffer[] = []
      req.on('data', c => chunks.push(c))
      req.on('end', () => {
        posts += 1 // processed: prompt submitted / session created
        req.socket.resetAndDestroy()
        void res
      })
    })

    const base = await listen(server)

    const postOnce = () =>
      withRetry(
        (state: any) =>
          new Promise((resolve, reject) => {
            const body = Buffer.from(JSON.stringify({ prompt: 'hello' }))

            const req = http.request(
              new URL(`${base}/api/prompt`),
              {
                agent: jsonAgentFor('http:'),
                method: 'POST',
                headers: { 'content-type': 'application/json', 'content-length': String(body.length) }
              },
              res => {
                res.resume()
                res.on('end', () => resolve(null))
              }
            )

            req.on('error', reject)
            state.bodySent = true
            req.write(body)
            req.end()
          }),
        { method: 'POST', delayFn: () => Promise.resolve() }
      )

    try {
      await expect(postOnce()).rejects.toSatisfy((error: any) => isTransientTransportError(error))
      expect(posts).toBe(1) // exactly one server-side submission — no retry
    } finally {
      server.close()
    }
  }, 20_000)
})

describe('httpStatusError', () => {
  it('carries the integer statusCode downstream classifiers read, plus the legacy "<status>: <body>" message', () => {
    const err = httpStatusError(401, '{"error":"session_expired"}', 'Unauthorized')

    expect(err).toBeInstanceOf(Error)
    expect(err.statusCode).toBe(401)
    expect(err.message).toBe('401: {"error":"session_expired"}')
  })

  it('falls back to the status message, then to an empty detail, when the body is empty', () => {
    expect(httpStatusError(503, '', 'Service Unavailable').message).toBe('503: Service Unavailable')
    expect(httpStatusError(403, '', undefined).message).toBe('403: ')
    expect(httpStatusError(403, '', undefined).statusCode).toBe(403)
  })

  it('normalizes a missing/invalid status to 500 exactly like the `res.statusCode || 500` guard', () => {
    expect(httpStatusError(undefined, 'boom').statusCode).toBe(500)
    expect(httpStatusError(undefined, 'boom').message).toBe('500: boom')
    expect(httpStatusError(0, 'boom').statusCode).toBe(500)
  })
})

describe('htmlResponseError', () => {
  it('names an auth redirect with its Location for 3xx and keeps the endpoint-missing capability wording for 2xx HTML', () => {
    const redirected = htmlResponseError(
      'https://gateway.example.com/api/profiles',
      302,
      'https://sso.example.com/login?next=%2Fapi%2Fprofiles'
    ).message

    expect(redirected).toContain('status 302')
    expect(redirected).toContain('to https://sso.example.com/login?next=%2Fapi%2Fprofiles')
    expect(redirected).toMatch(/authentication proxy/)
    expect(redirected).not.toContain('endpoint is likely missing')
    expect(htmlResponseError('https://gateway.example.com/api/profiles', 307).message).toMatch(
      /redirected \(status 307\)\. This is usually/
    )
    expect(htmlResponseError('https://gateway.example.com/api/missing', 200).message).toContain(
      'endpoint is likely missing'
    )
  })

  it('does not blame credentials when the redirect only fixes the scheme or a trailing slash', () => {
    for (const [url, location] of [
      ['http://gateway.example.com/api/profiles', 'https://gateway.example.com/api/profiles'],
      ['https://gateway.example.com/api/profiles', '/api/profiles/'],
      ['https://gateway.example.com/hermes/api/health', 'https://gateway.example.com/hermes/api/health/']
    ]) {
      const message = htmlResponseError(url, 301, location).message

      expect(message).toContain(`to ${location}`)
      expect(message).toMatch(/scheme or trailing slash/)
      expect(message).not.toMatch(/authentication proxy/)
    }

    expect(
      htmlResponseError('https://gateway.example.com/api/profiles', 302, 'https://gateway.example.com/login').message
    ).toMatch(/authentication proxy/)
  })
})

describe('withRequestDeadline', () => {
  it('destroys and rejects a request whose socket never arrives, exactly once', async () => {
    vi.useFakeTimers()

    try {
      const destroyed: Error[] = []
      const request = {
        destroy(error?: Error) {
          destroyed.push(error as Error)
        }
      }
      const resolve = vi.fn()
      const reject = vi.fn()
      const settle = withRequestDeadline<unknown>(request, 250, resolve, reject)

      expect(vi.getTimerCount()).toBe(1)

      await vi.advanceTimersByTimeAsync(249)

      expect(destroyed).toEqual([])
      expect(reject).not.toHaveBeenCalled()

      await vi.advanceTimersByTimeAsync(1)

      expect(destroyed).toHaveLength(1)
      expect(destroyed[0].message).toBe('Timed out connecting to Hermes backend after 250ms')
      expect(reject).toHaveBeenCalledTimes(1)
      expect(reject).toHaveBeenCalledWith(destroyed[0])
      // Fired timer is gone, and the loser (a destroyed request's 'error'
      // event, a late response) cannot settle the promise again.
      expect(vi.getTimerCount()).toBe(0)

      settle.reject(new Error('socket hang up'))
      settle.resolve('late response')

      expect(reject).toHaveBeenCalledTimes(1)
      expect(resolve).not.toHaveBeenCalled()
    } finally {
      vi.useRealTimers()
    }
  })

  it('clears the timer when the request settles first', async () => {
    vi.useFakeTimers()

    try {
      const destroy = vi.fn()
      const resolve = vi.fn()
      const settle = withRequestDeadline<unknown>({ destroy }, 100, resolve, vi.fn())

      settle.resolve('fast')
      await vi.advanceTimersByTimeAsync(500)

      expect(resolve).toHaveBeenCalledWith('fast')
      expect(destroy).not.toHaveBeenCalled()
      expect(vi.getTimerCount()).toBe(0)
    } finally {
      vi.useRealTimers()
    }
  })

  it('rejects a request queued behind a stalled socket pool', async () => {
    // The reported shape: the pool's only socket is held by a stalled read, so
    // a later request never gets one — `req.setTimeout` never arms — and
    // pre-fix it waited forever.
    const server = http.createServer(() => {
      // Never respond: the first request holds the pool's only socket.
    })
    const base = await listen(server)
    const agent = new http.Agent({ keepAlive: true, maxSockets: 1 })
    const hung = http.request(new URL(`${base}/api/sessions`), { agent, method: 'GET' })

    hung.on('error', () => undefined)
    hung.end()

    const queued = (): Promise<unknown> =>
      new Promise((resolve, reject) => {
        const req = http.request(new URL(`${base}/api/sessions`), { agent, method: 'GET' })
        const { reject: fail, resolve: settle } = withRequestDeadline<unknown>(req, 100, resolve, reject)

        req.on('error', fail)
        req.on('response', res => {
          res.resume()
          res.on('end', () => settle('ok'))
        })
        req.end()
      })

    try {
      await expect(queued()).rejects.toThrow('Timed out connecting to Hermes backend after 100ms')
      // The deadline dropped the queued request, not the stalled one.
      expect(hung.destroyed).toBe(false)
    } finally {
      hung.destroy()
      agent.destroy()
      server.close()
    }
  }, 10_000)
})

describe('wantsCompressedJson', () => {
  it('skips a local loopback backend but compresses remote backends including SSH port forwards', () => {
    expect(wantsCompressedJson('http://127.0.0.1:9119/api/sessions')).toBe(false)
    expect(wantsCompressedJson('http://localhost:9119/api/sessions')).toBe(false)
    expect(wantsCompressedJson('http://[::1]:9119/api/sessions')).toBe(false)
    expect(wantsCompressedJson('http://127.0.0.1:9119/api/sessions', true)).toBe(true)
    expect(wantsCompressedJson('http://192.168.1.20:9119/api/sessions')).toBe(true)
  })
})

describe('decodeResponseBody', () => {
  const sample = JSON.stringify({ sessions: Array.from({ length: 40 }, (_, i) => ({ id: `s-${i}`, title: 'hello world' })) })
  const sampleBuf = Buffer.from(sample, 'utf8')

  it('decompresses gzip, br, deflate and passes identity through', () => {
    expect(decodeResponseBody(zlib.gzipSync(sampleBuf), 'gzip').toString('utf8')).toBe(sample)
    expect(decodeResponseBody(zlib.gzipSync(sampleBuf), 'x-gzip').toString('utf8')).toBe(sample)
    expect(decodeResponseBody(zlib.brotliCompressSync(sampleBuf), 'br').toString('utf8')).toBe(sample)
    expect(decodeResponseBody(zlib.deflateSync(sampleBuf), 'deflate').toString('utf8')).toBe(sample)
    expect(decodeResponseBody(sampleBuf, 'identity').toString('utf8')).toBe(sample)
    expect(decodeResponseBody(sampleBuf, undefined).toString('utf8')).toBe(sample)
    expect(decodeResponseBody(Buffer.alloc(0), 'gzip').length).toBe(0)
  })

  it('enforces maxOutputLength with a clear size error to reject decompression bombs', () => {
    const bomb = zlib.gzipSync(Buffer.alloc(64 * 1024, 'a'))

    expect(() => decodeResponseBody(bomb, 'gzip', 4096)).toThrow(/exceeded maximum JSON size/)
  })
})

describe('ConditionalJsonCache and conditional headers', () => {
  it('isolates cache entries across auth/profile scopes and never leaks mutations', () => {
    const cache = new ConditionalJsonCache({ maxEntries: 4, maxEntryBytes: 1024, maxTotalBytes: 4096 })
    const url = 'https://gw.example.com/api/profiles/sessions?profile=all'
    const scopeA = conditionalCacheScope('json', 'token-a', 'profile-a')
    const scopeB = conditionalCacheScope('json', 'token-b', 'profile-a')

    expect(scopeA).not.toBe(scopeB)
    cache.set(scopeA, url, '"etag-a"', JSON.stringify({ items: [1, 2] }))

    expect(cache.get(scopeB, url)).toBeUndefined()

    const first = cache.touch(scopeA, url) as { items: number[] }
    first.items.push(999)

    const second = cache.touch(scopeA, url) as { items: number[] }
    expect(second.items).toEqual([1, 2])
  })

  it('evicts least-recently-used entries by count and byte budget, and honors in-flight 304 fallback', () => {
    const cache = new ConditionalJsonCache({ maxEntries: 2, maxEntryBytes: 1024, maxTotalBytes: 2048 })
    const headersA: Record<string, string> = { Authorization: 'Bearer tok' }

    cache.set(conditionalCacheScope('json', 'Bearer tok', '', '', ''), 'http://h/a', '"ea"', '{"id":"a"}')
    const ctxA = prepareConditionalHeaders('GET', 'http://h/a', headersA, ['json'], { cache })
    expect(headersA['Accept-Encoding']).toBe(ACCEPT_ENCODING_JSON)
    expect(headersA['If-None-Match']).toBe('"ea"')

    // Evict /a while its conditional GET is in flight.
    cache.set(ctxA.scope, 'http://h/b', '"eb"', '{"id":"b"}')
    cache.set(ctxA.scope, 'http://h/c', '"ec"', '{"id":"c"}')
    expect(cache.get(ctxA.scope, 'http://h/a')).toBeUndefined()

    // 304 still resolves from the in-flight fallback snapshot and restores the cache entry.
    const res = resolveNotModified(ctxA, 'http://h/a', '"ea-new"', cache)
    expect(res).toEqual({ status: 'hit', value: { id: 'a' } })
    expect(cache.get(ctxA.scope, 'http://h/a')?.etag).toBe('"ea-new"')
  })

  it('signals conflict and refetches unconditionally when concurrent 304 collides with a changed cache (revert or delayed response)', async () => {
    const cache = new ConditionalJsonCache()
    let serverEtag = '"e1"'
    let serverBody = '{"pinned":false}'
    let reqCount = 0

    const server = http.createServer((req, res) => {
      reqCount += 1

      if (req.headers['if-none-match'] === serverEtag) {
        res.writeHead(304, { 'Cache-Control': 'no-cache', ETag: serverEtag })
        res.end()

        return
      }

      res.writeHead(200, { 'Cache-Control': 'no-cache', 'Content-Type': 'application/json', ETag: serverEtag })
      res.end(serverBody)
    })

    const base = await listen(server)
    const url = `${base}/api/sessions`
    const seedScope = conditionalCacheScope('json', 'Bearer tok', '', '', '')
    cache.set(seedScope, url, '"e1"', '{"pinned":false}')

    const doGet = (bypassConditional: boolean, preInjectConflict?: () => void): Promise<JsonCacheValue> =>
      new Promise((resolve, reject) => {
        const headers: Record<string, string> = { Authorization: 'Bearer tok' }
        const conditional = prepareConditionalHeaders('GET', url, headers, ['json'], {
          bypass: bypassConditional,
          cache
        })
        preInjectConflict?.()
        const req = http.request(new URL(url), { headers, method: 'GET' }, res => {
          wireJsonHttpResponse(res, { cache, conditional, fail: reject, settle: resolve, url })
        })
        req.on('error', reject)
        req.end()
      })

    try {
      // Case 1 (revert e1 -> e2 -> e1): request sends If-None-Match: "e1", overlapping request caches "e2",
      // server reverts to "e1" and answers 304. Conflict retry refetches without If-None-Match and restores "e1".
      const reverted = await withConditionalConflictRetry(bypass =>
        doGet(bypass, () => {
          if (!bypass) {
            cache.set(seedScope, url, '"e2"', '{"pinned":true}')
          }
        })
      )
      expect(reverted).toEqual({ pinned: false })
      expect(cache.get(seedScope, url)).toEqual({ body: '{"pinned":false}', etag: '"e1"' })
      expect(reqCount).toBe(2)

      // Case 2 (delayed v1 while server stayed on e2): request sends "e1", server has moved to "e2",
      // conflict retry refetches unconditionally and resolves {"pinned":true}.
      const ctx = prepareConditionalHeaders('GET', url, { Authorization: 'Bearer tok' }, ['json'], { cache })
      cache.set(seedScope, url, '"e2"', '{"pinned":true}')
      expect(resolveNotModified(ctx, url, '"e1"', cache)).toEqual({ status: 'conflict' })
      expect(cache.get(seedScope, url)).toEqual({ body: '{"pinned":true}', etag: '"e2"' })
    } finally {
      server.close()
    }
  })

  it('preserves HTTP status error when a >=400 response has malformed gzip bytes', async () => {
    const server = http.createServer((_req, res) => {
      res.writeHead(502, { 'Content-Encoding': 'gzip', 'Content-Type': 'text/plain' })
      res.end(Buffer.from('not-valid-gzip-gateway-error'))
    })
    const base = await listen(server)
    const url = `${base}/api/fail`

    try {
      const error = await new Promise<Error>((resolve, reject) => {
        const req = http.request(new URL(url), { method: 'GET' }, res => {
          wireJsonHttpResponse(res, {
            conditional: { enabled: false, scope: '' },
            fail: resolve,
            settle: () => reject(new Error('expected HTTP 502 error')),
            url
          })
        })
        req.on('error', reject)
        req.end()
      })
      expect(readStatusCode(error)).toBe(502)
    } finally {
      server.close()
    }
  })
  it('skips conditional caching for non-GET methods and caller-supplied If-None-Match', () => {
    const cache = new ConditionalJsonCache()
    const postHeaders: Record<string, string> = {}
    const postCtx = prepareConditionalHeaders('POST', 'http://h/x', postHeaders, ['json'], { cache })
    expect(postCtx.enabled).toBe(false)
    expect(postHeaders['Accept-Encoding']).toBe(ACCEPT_ENCODING_JSON)

    const customHeaders: Record<string, string> = { 'If-None-Match': '"manual"' }
    const customCtx = prepareConditionalHeaders('GET', 'http://h/x', customHeaders, ['json'], {
      addAcceptEncoding: false,
      cache
    })
    expect(customCtx.enabled).toBe(false)
    expect(customHeaders['Accept-Encoding']).toBeUndefined()
  })

  it('round-trips gzipped 200 and conditional 304 against a real HTTP server', async () => {
    const payload = JSON.stringify({ sessions: Array.from({ length: 50 }, (_, i) => ({ id: `s-${i}`, body: 'x'.repeat(40) })) })
    const etag = '"srv-etag-1"'
    let sentBytes = 0

    const server = http.createServer((req, res) => {
      if (req.headers['if-none-match'] === etag) {
        res.writeHead(304, { 'Cache-Control': 'no-cache', ETag: etag })
        res.end()

        return
      }

      const acceptsGzip = String(req.headers['accept-encoding'] || '').includes('gzip')
      const body = acceptsGzip ? zlib.gzipSync(Buffer.from(payload, 'utf8')) : Buffer.from(payload, 'utf8')
      sentBytes += body.length
      res.writeHead(200, {
        'Cache-Control': 'no-cache',
        ...(acceptsGzip ? { 'Content-Encoding': 'gzip' } : {}),
        'Content-Type': 'application/json',
        ETag: etag
      })
      res.end(body)
    })

    const base = await listen(server)
    const cache = new ConditionalJsonCache()
    const url = `${base}/api/profiles/sessions?profile=all`

    const doGet = (): Promise<{ status: number; value: JsonCacheValue }> =>
      new Promise((resolve, reject) => {
        const headers: Record<string, string> = { 'X-Hermes-Session-Token': 'secret' }
        const conditional = prepareConditionalHeaders('GET', url, headers, ['json'], { cache })
        const req = http.request(new URL(url), { headers, method: 'GET' }, res => {
          wireJsonHttpResponse(res, {
            cache,
            conditional,
            fail: reject,
            settle: value => resolve({ status: res.statusCode ?? 0, value }),
            url
          })
        })
        req.on('error', reject)
        req.end()
      })

    try {
      const first = await doGet()
      expect(first.status).toBe(200)
      expect(sentBytes).toBeLessThan(payload.length / 4)

      const second = await doGet()
      expect(second.status).toBe(304)
      expect(second.value).toEqual(first.value)
    } finally {
      server.close()
    }
  })
})

describe('WAN gzip negotiation and transparent response decompression', () => {
  it('adds Accept-Encoding: gzip by default and preserves explicit caller overrides (any casing)', () => {
    expect(withDefaultAcceptEncoding({ 'Content-Type': 'application/json' })).toEqual({
      'Accept-Encoding': 'gzip',
      'Content-Type': 'application/json'
    })

    expect(withDefaultAcceptEncoding({ 'Accept-Encoding': 'identity' })).toEqual({
      'Accept-Encoding': 'identity'
    })

    expect(withDefaultAcceptEncoding({ 'accept-encoding': 'br, gzip' })).toEqual({
      'accept-encoding': 'br, gzip'
    })
  })

  it('transparently gunzips gzipped JSON responses and falls back to plain UTF-8 identity responses', async () => {
    const payload = { messages: Array.from({ length: 40 }, (_, i) => ({ id: i, text: `msg-${i}-payload` })) }
    const json = JSON.stringify(payload)
    const compressed = zlib.gzipSync(Buffer.from(json, 'utf8'))

    const seenAcceptEncodings: Array<string | undefined> = []

    const server = http.createServer((req, res) => {
      seenAcceptEncodings.push(req.headers['accept-encoding'])

      if (req.url === '/gzip') {
        res.writeHead(200, { 'Content-Encoding': 'gzip', 'Content-Type': 'application/json' })
        res.end(compressed)

        return
      }

      if (req.url === '/gzip-error') {
        res.writeHead(502, { 'Content-Encoding': 'gzip', 'Content-Type': 'application/json' })
        res.end(zlib.gzipSync(Buffer.from(JSON.stringify({ detail: 'upstream down' }), 'utf8')))

        return
      }

      res.writeHead(200, { 'Content-Type': 'application/json' })
      res.end(json)
    })

    await new Promise<void>(resolve => server.listen(0, '127.0.0.1', resolve))
    const { port } = server.address() as AddressInfo

    const request = (path: string, customHeaders: Record<string, string> = {}) =>
      new Promise<{ statusCode: number; text: string }>((resolve, reject) => {
        const req = http.request(
          `http://127.0.0.1:${port}${path}`,
          { headers: withDefaultAcceptEncoding(customHeaders), method: 'GET' },
          res => {
            const chunks: Buffer[] = []
            res.on('error', reject)
            res.on('data', chunk => chunks.push(chunk))
            res.on('end', () => {
              decodeHttpResponseBody(chunks, res.headers['content-encoding'])
                .then(text => resolve({ statusCode: res.statusCode || 500, text }))
                .catch(reject)
            })
          }
        )

        req.on('error', reject)
        req.end()
      })

    try {
      const gzipRes = await request('/gzip')
      expect(JSON.parse(gzipRes.text)).toEqual(payload)

      const gzipErr = await request('/gzip-error')
      expect(gzipErr.statusCode).toBe(502)
      expect(JSON.parse(gzipErr.text)).toEqual({ detail: 'upstream down' })

      const plainRes = await request('/plain')
      expect(JSON.parse(plainRes.text)).toEqual(payload)

      const identityRes = await request('/plain', { 'Accept-Encoding': 'identity' })
      expect(JSON.parse(identityRes.text)).toEqual(payload)

      expect(seenAcceptEncodings).toEqual(['gzip', 'gzip', 'gzip', 'identity'])
    } finally {
      await new Promise<void>(resolve => server.close(() => resolve()))
    }
  })

  it('handles empty buffers cleanly and rejects corrupt gzip payloads', async () => {
    await expect(decodeHttpResponseBody([], 'gzip')).resolves.toBe('')
    await expect(decodeHttpResponseBody([Buffer.alloc(0)], 'gzip')).resolves.toBe('')
    await expect(decodeHttpResponseBody([Buffer.from('not valid gzip bytes')], 'gzip')).rejects.toThrow(
      /Failed to decompress gzip response/
    )
  })

  it('rejects oversized decoded gzip bombs and oversized wire bodies cleanly', async () => {
    // Highly compressible payload (64 KiB of zeros compresses to <150 bytes on wire).
    const bomb = zlib.gzipSync(Buffer.alloc(64 * 1024, 0x41))
    expect(bomb.length).toBeLessThan(1024)

    await expect(decodeHttpResponseBody([bomb], 'gzip', { maxDecodedBytes: 4096 })).rejects.toThrow(
      /Decoded response body exceeded limit/
    )

    await expect(decodeHttpResponseBody([Buffer.alloc(2048, 0x61)], undefined, { maxWireBytes: 1024 })).rejects.toThrow(
      /exceeded wire limit/
    )
  })

  it('decodes stacked Content-Encoding codings in reverse order and rejects unsupported codings explicitly', async () => {
    const payload = JSON.stringify({ ok: true, stacked: 'deflate-then-gzip' })
    // Apply deflate first, then gzip -> header lists 'deflate, gzip', decode reverses (gzip -> deflate).
    const deflated = zlib.deflateSync(Buffer.from(payload, 'utf8'))
    const stacked = zlib.gzipSync(deflated)

    await expect(decodeHttpResponseBody([stacked], 'deflate, gzip')).resolves.toBe(payload)

    // Also verify brotli + gzip stacking.
    const brThenGzip = zlib.gzipSync(zlib.brotliCompressSync(Buffer.from(payload, 'utf8')))
    await expect(decodeHttpResponseBody([brThenGzip], 'br, gzip')).resolves.toBe(payload)

    // Unsupported coding MUST reject explicitly (never return gibberish).
    await expect(decodeHttpResponseBody([Buffer.from('fake-zstd')], 'zstd')).rejects.toThrow(
      /Unsupported Content-Encoding: zstd/
    )
    await expect(decodeHttpResponseBody([Buffer.from('fake')], 'gzip, unknown-codec')).rejects.toThrow(
      /Unsupported Content-Encoding: unknown-codec/
    )
  })

  it('preserves HTTP 4xx/5xx status codes via readHttpJsonResponse even when body decompression fails or overflows', async () => {
    const server = http.createServer((req, res) => {
      if (req.url === '/500-corrupt-gzip') {
        res.writeHead(500, 'Internal Server Error', { 'Content-Encoding': 'gzip', 'Content-Type': 'application/json' })
        res.end(Buffer.from('corrupt-gzip-payload'))

        return
      }

      if (req.url === '/401-unsupported') {
        res.writeHead(401, 'Unauthorized', { 'Content-Encoding': 'zstd', 'Content-Type': 'application/json' })
        res.end(Buffer.from('not-zstd'))

        return
      }

      if (req.url === '/200-bomb') {
        res.writeHead(200, { 'Content-Encoding': 'gzip', 'Content-Type': 'application/json' })
        res.end(zlib.gzipSync(Buffer.from(JSON.stringify({ pad: 'A'.repeat(32_768) }), 'utf8')))

        return
      }

      if (req.url === '/200-wire-over') {
        res.writeHead(200, { 'Content-Type': 'application/json' })
        res.end(Buffer.alloc(4096, 0x78))

        return
      }

      res.writeHead(200, { 'Content-Encoding': 'deflate, gzip', 'Content-Type': 'application/json' })
      res.end(zlib.gzipSync(zlib.deflateSync(Buffer.from(JSON.stringify({ ok: true }), 'utf8'))))
    })

    await new Promise<void>(resolve => server.listen(0, '127.0.0.1', resolve))
    const { port } = server.address() as AddressInfo

    const fetchViaReader = (path: string, opts?: { maxDecodedBytes?: number; maxWireBytes?: number }) =>
      new Promise<unknown>((resolve, reject) => {
        const url = `http://127.0.0.1:${port}${path}`
        const req = http.request(url, { headers: withDefaultAcceptEncoding({}), method: 'GET' }, res => {
          readHttpJsonResponse(res, url, opts).then(resolve, reject)
        })
        req.on('error', reject)
        req.end()
      })

    try {
      // 500 with corrupt gzip preserves statusCode 500!
      const err500 = await fetchViaReader('/500-corrupt-gzip').catch((e: unknown) => e)
      expect(err500).toBeInstanceOf(Error)
      expect(readStatusCode(err500)).toBe(500)
      expect((err500 as Error).message).toMatch(/^500:/)

      // 401 with unsupported encoding preserves statusCode 401!
      const err401 = await fetchViaReader('/401-unsupported').catch((e: unknown) => e)
      expect(err401).toBeInstanceOf(Error)
      expect(readStatusCode(err401)).toBe(401)
      expect((err401 as Error).message).toMatch(/^401:/)

      // 200 gzip bomb rejects cleanly when decoded ceiling is exceeded!
      await expect(fetchViaReader('/200-bomb', { maxDecodedBytes: 4096 })).rejects.toThrow(
        /Decoded response body exceeded limit/
      )

      // 200 wire overflow aborts cleanly!
      await expect(fetchViaReader('/200-wire-over', { maxWireBytes: 1024 })).rejects.toThrow(/exceeded wire limit/)

      // Stacked encoding succeeds cleanly!
      await expect(fetchViaReader('/200-stacked')).resolves.toEqual({ ok: true })
    } finally {
      await new Promise<void>(resolve => server.close(() => resolve()))
    }
  })

  it('preserves Retry-After on plain, gzipped, wire-overflow, decoded-overflow, and corrupt-gzip >=400 responses', async () => {
    const server = http.createServer((req, res) => {
      if (req.url === '/429-plain') {
        res.writeHead(429, 'Too Many Requests', { 'Content-Type': 'application/json', 'Retry-After': '17' })
        res.end(JSON.stringify({ error: 'slow_down' }))

        return
      }

      if (req.url === '/429-gzip') {
        res.writeHead(429, 'Too Many Requests', {
          'Content-Encoding': 'gzip',
          'Content-Type': 'application/json',
          'Retry-After': 'Thu, 24 Sep 2026 00:00:45 GMT'
        })
        res.end(zlib.gzipSync(Buffer.from(JSON.stringify({ error: 'slow_down' }), 'utf8')))

        return
      }

      if (req.url === '/429-no-header') {
        res.writeHead(429, 'Too Many Requests', { 'Content-Type': 'application/json' })
        res.end(JSON.stringify({ error: 'slow_down' }))

        return
      }

      if (req.url === '/429-corrupt-gzip') {
        res.writeHead(429, 'Too Many Requests', {
          'Content-Encoding': 'gzip',
          'Content-Type': 'application/json',
          'Retry-After': '31'
        })
        res.end(Buffer.from('not-valid-gzip'))

        return
      }

      if (req.url === '/429-decoded-over') {
        res.writeHead(429, 'Too Many Requests', {
          'Content-Encoding': 'gzip',
          'Content-Type': 'application/json',
          'Retry-After': '53'
        })
        res.end(zlib.gzipSync(Buffer.alloc(16 * 1024, 0x61)))

        return
      }

      res.writeHead(429, 'Too Many Requests', { 'Content-Type': 'application/json', 'Retry-After': '42' })
      res.end(Buffer.alloc(4096, 0x78))
    })

    await new Promise<void>(resolve => server.listen(0, '127.0.0.1', resolve))
    const { port } = server.address() as AddressInfo

    const fetchViaReader = (path: string, opts?: { maxDecodedBytes?: number; maxWireBytes?: number }) =>
      new Promise<unknown>((resolve, reject) => {
        const url = `http://127.0.0.1:${port}${path}`
        const req = http.request(url, { headers: withDefaultAcceptEncoding({}), method: 'GET' }, res => {
          readHttpJsonResponse(res, url, opts).then(resolve, reject)
        })
        req.on('error', reject)
        req.end()
      })

    try {
      const plain = (await fetchViaReader('/429-plain').catch((e: unknown) => e)) as Error & { retryAfter?: string }
      expect(readStatusCode(plain)).toBe(429)
      expect(plain.retryAfter).toBe('17')

      const gzipped = (await fetchViaReader('/429-gzip').catch((e: unknown) => e)) as Error & { retryAfter?: string }
      expect(readStatusCode(gzipped)).toBe(429)
      expect(gzipped.retryAfter).toBe('Thu, 24 Sep 2026 00:00:45 GMT')

      const noHeader = (await fetchViaReader('/429-no-header').catch((e: unknown) => e)) as Error & {
        retryAfter?: string
      }
      expect(readStatusCode(noHeader)).toBe(429)
      expect(noHeader.retryAfter).toBeUndefined()

      const corrupt = (await fetchViaReader('/429-corrupt-gzip').catch((e: unknown) => e)) as Error & {
        retryAfter?: string
      }
      expect(readStatusCode(corrupt)).toBe(429)
      expect(corrupt.retryAfter).toBe('31')

      const decodedOver = (await fetchViaReader('/429-decoded-over', { maxDecodedBytes: 4096 }).catch(
        (e: unknown) => e
      )) as Error & { retryAfter?: string }
      expect(readStatusCode(decodedOver)).toBe(429)
      expect(decodedOver.retryAfter).toBe('53')

      const overflow = (await fetchViaReader('/429-wire-over', { maxWireBytes: 1024 }).catch(
        (e: unknown) => e
      )) as Error & { retryAfter?: string }
      expect(readStatusCode(overflow)).toBe(429)
      expect(overflow.retryAfter).toBe('42')

      // Stream error after >=400 headers (e.g. abrupt socket drop mid-body) still preserves status + Retry-After.
      const fakeStream = new EventEmitter() as http.IncomingMessage
      fakeStream.statusCode = 429
      fakeStream.statusMessage = 'Too Many Requests'
      fakeStream.headers = { 'retry-after': '29' }
      const streamErrPromise = readHttpJsonResponse(fakeStream, 'http://127.0.0.1/429-stream-error').catch(
        (e: unknown) => e
      )
      fakeStream.emit('error', Object.assign(new Error('socket hang up'), { code: 'ECONNRESET' }))
      const streamErr = (await streamErrPromise) as Error & { retryAfter?: string }
      expect(readStatusCode(streamErr)).toBe(429)
      expect(streamErr.retryAfter).toBe('29')
    } finally {
      await new Promise<void>(resolve => server.close(() => resolve()))
    }
  })
})
