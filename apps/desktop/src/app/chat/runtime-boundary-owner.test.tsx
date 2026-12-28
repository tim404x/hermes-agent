import { useStore } from '@nanostores/react'
import { QueryClient, QueryClientProvider } from '@tanstack/react-query'
import { act, cleanup, fireEvent, render, screen, waitFor } from '@testing-library/react'
import { atom } from 'nanostores'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import { CronUndoAction } from '@/components/assistant-ui/tool/cron-undo'
import { createClientSessionState } from '@/lib/chat-runtime'
import { resolveOwnerNow, setApiRequestConnection } from '@/api/client'
import { getLatestSessionMessages } from '@/api/sessions'
import { useTranscriptWindow } from '@/components/assistant-ui/thread/transcript-window'
import { useTimelineHistory } from '@/components/assistant-ui/thread/use-timeline-history'
import { $fleetRoster } from '@/store/fleet-roster'
import { setFreeTierNotices } from '@/store/free-tier-notices'
import { $primaryGatewayRoute } from '@/store/gateway-primary-route'
import { $activeGatewayProfile, $activeProfile, $profiles } from '@/store/profile'
import {
  $activeSessionId,
  $messages,
  $messagingSessions,
  $sessions,
  $unlistedSessionOwnerRows,
  _resetSessionOwnerHintsForTests,
  forgetSessionOwnerHintsForSession,
  setConnection,
  setMessagingListServer,
  setSessionOwnerHint
} from '@/store/session'
import type { SessionOwnerScope } from '@/store/session-request-router'
import { sessionOwnerRouteFromRow } from '@/store/session-request-router'
import { $sessionStates, $sessionTiles, clearAllSessionStates } from '@/store/session-states'
import { clearTranscriptTailPaging, recordTranscriptTail } from '@/store/transcript-tail'
import { makeSessionInfo } from '@/test/session-info'

import { useAgentName } from './composer/portal/portal-voice-strip'
import { type ComposerScope, ComposerScopeProvider, MAIN_COMPOSER_SCOPE, useComposerScope } from './composer/scope'
import { useFreeTierChatOwner } from './free-tier-composer'
import type * as SessionTileOwner from './session-tile-owner'
import { enrichSessionOwnerRoute, tileOwnerRoute } from './session-tile-owner'
import { PRIMARY_SESSION_VIEW, SessionViewProvider } from './session-view'
import { useChatAgentScope } from './use-chat-agent-scope'
import { useChatOwner } from './use-chat-owner'

import { ChatRuntimeBoundary } from '.'

vi.mock('./session-tile-owner', async importOriginal => {
  const actual = await importOriginal<typeof SessionTileOwner>()

  return {
    ...actual,
    enrichSessionOwnerRoute: vi.fn(actual.enrichSessionOwnerRoute),
    tileOwnerRoute: vi.fn(actual.tileOwnerRoute)
  }
})

function ScopeProbe() {
  const scope = useComposerScope()
  const agent = useAgentName(scope.displayProfile || scope.profile, scope.connectionId)

  return (
    <div
      data-agent={agent}
      data-connection={scope.connectionId ?? ''}
      data-display-profile={scope.displayProfile ?? ''}
      data-profile={scope.profile ?? ''}
      data-profileonly={String(Boolean(scope.profileOnly))}
      data-testid="scope"
      data-unresolved={String(Boolean(scope.ownerUnresolved))}
    />
  )
}

function NoticeProbe({ surfaceConnectionId }: { surfaceConnectionId?: null | string }) {
  const owner = useFreeTierChatOwner('stored-beta', surfaceConnectionId)

  return (
    <div
      data-connection={owner.ownerConnectionId ?? ''}
      data-readonly={String(owner.readOnly)}
      data-testid="notice"
    />
  )
}

type BoundaryOwner = { connectionId: string; profile: string }

function mountBoundary(
  $storedId = atom<string | null>(null),
  scope?: ComposerScope,
  runtimeIdOrRouteOwner?: null | string | BoundaryOwner,
  routeOwnerOrSurfaceConn?: null | string | BoundaryOwner,
  surfaceConnectionIdArg?: null | string
) {
  const isOwnerObj = typeof runtimeIdOrRouteOwner === 'object' && runtimeIdOrRouteOwner !== null
  const runtimeId = isOwnerObj
    ? 'runtime'
    : runtimeIdOrRouteOwner === undefined
      ? 'runtime'
      : runtimeIdOrRouteOwner
  const routeOwner = isOwnerObj
    ? runtimeIdOrRouteOwner
    : typeof routeOwnerOrSurfaceConn === 'object'
      ? routeOwnerOrSurfaceConn
      : undefined
  const surfaceConnectionId =
    surfaceConnectionIdArg !== undefined
      ? surfaceConnectionIdArg
      : isOwnerObj && (typeof routeOwnerOrSurfaceConn === 'string' || routeOwnerOrSurfaceConn === null)
        ? routeOwnerOrSurfaceConn
        : undefined
  const view = {
    ...PRIMARY_SESSION_VIEW,
    $messages,
    $runtimeId: atom<string | null>(runtimeId),
    $storedId
  }

  const boundary = (
    <SessionViewProvider value={view}>
      <ChatRuntimeBoundary
        busy={false}
        onCancel={vi.fn()}
        onEdit={vi.fn()}
        onReload={vi.fn()}
        onThreadMessagesChange={vi.fn()}
        routeOwner={routeOwner}
        suppressMessages
      >
        <ScopeProbe />
      </ChatRuntimeBoundary>
      {surfaceConnectionId === undefined ? null : <NoticeProbe surfaceConnectionId={surfaceConnectionId} />}
    </SessionViewProvider>
  )

  render(scope ? <ComposerScopeProvider value={scope}>{boundary}</ComposerScopeProvider> : boundary)
}

function streamFlushes(count: number) {
  for (let index = 0; index < count; index += 1) {
    act(() => $messages.set([{ id: `m${index}`, parts: [], role: 'assistant' }] as never))
  }
}

describe('ChatRuntimeBoundary session owner scope', () => {
  beforeEach(() => {
    _resetSessionOwnerHintsForTests({ storage: true })
    $activeGatewayProfile.set('alpha')
    $activeProfile.set('alpha')
    $profiles.set([
      { display_name: 'Alpha', is_default: false, name: 'alpha' },
      { display_name: 'Beta', is_default: false, name: 'beta' },
      { display_name: 'Remote Beta', is_default: false, name: 'remote-beta' }
    ] as never)
    $activeSessionId.set('runtime')
    $messages.set([])
    $sessions.set([makeSessionInfo({ id: 'stored-beta', message_count: 1, profile: 'beta' })])
    setConnection({ connectionId: 'local', mode: 'local' } as never)
    setFreeTierNotices([])
    vi.mocked(tileOwnerRoute).mockClear()
    vi.mocked(enrichSessionOwnerRoute).mockClear()
  })

  afterEach(() => {
    cleanup()
    clearAllSessionStates()
    clearTranscriptTailPaging()
    setApiRequestConnection(null)
    $fleetRoster.set(null)
    $sessionTiles.set([])
    $primaryGatewayRoute.set({ connectionId: null, mode: null })
    $activeGatewayProfile.set('default')
    $activeProfile.set('default')
    $profiles.set([])
    $activeSessionId.set(null)
    $messages.set([])
    $sessions.set([])
    $messagingSessions.set([])
    $unlistedSessionOwnerRows.set([])
    setMessagingListServer(null)
    setConnection(null)
    setFreeTierNotices([])
  })

  it('names one mounted chat surface through a draft-to-stored round trip', () => {
    const $storedId = atom<string | null>(null)
    mountBoundary($storedId)

    expect(screen.getByTestId('scope').dataset.agent).toBe('Alpha')

    act(() => $storedId.set('stored-beta'))

    expect(screen.getByTestId('scope').dataset.agent).toBe('Beta')

    act(() => $storedId.set(null))

    expect(screen.getByTestId('scope').dataset.agent).toBe('Alpha')
  })

  it('keeps an unlisted chat on the scoped owner hint', () => {
    setSessionOwnerHint('stored-unlisted', { connectionId: 'local', profile: 'beta' })
    mountBoundary(atom<string | null>('stored-unlisted'))

    expect(screen.getByTestId('scope').dataset.agent).toBe('Beta')
  })

  it('keeps a scoped owner hint ahead of a same-id row from another connection', () => {
    setSessionOwnerHint('stored-beta', { connectionId: 'remote', profile: 'remote-beta' })
    $sessions.set([makeSessionInfo({ connection_id: 'local', id: 'stored-beta', profile: 'beta' })])
    $activeGatewayProfile.set('remote-beta')
    setConnection({ connectionId: 'remote', mode: 'remote' } as never)
    mountBoundary(atom<string | null>('stored-beta'))

    expect(screen.getByTestId('scope').dataset.connection).toBe('remote')
    expect(screen.getByTestId('scope').dataset.agent).toBe('remote-beta')
  })

  it('resolves one owner for the runtime and the notice when a local row shares the id', () => {
    // The collision: the list carries a local row for the same stored id, but
    // the surface was opened from a route that names a remote chat. Picking the
    // row here would gate the wrong chat's composer.
    $sessions.set([makeSessionInfo({ connection_id: 'local', id: 'stored-beta', profile: 'beta' })])
    $activeGatewayProfile.set('remote-beta')
    setConnection({ connectionId: 'remote', mode: 'remote' } as never)
    setFreeTierNotices([{ id: 'limit-local', placement: 'limit_card', title: 'Trial ended' }], 'local')

    mountBoundary(
      atom<string | null>('stored-beta'),
      undefined,
      { connectionId: 'remote', profile: 'remote-beta' },
      'remote'
    )

    expect(screen.getByTestId('scope').dataset.connection).toBe('remote')
    expect(screen.getByTestId('notice').dataset.connection).toBe('remote')
    // The local backend's limit card does not own this remote chat.
    expect(screen.getByTestId('notice').dataset.readonly).toBe('false')

    act(() => setFreeTierNotices([{ id: 'limit-remote', placement: 'limit_card', title: 'Trial ended' }], 'remote'))

    // A notice from the chat's own connection still owns it.
    expect(screen.getByTestId('notice').dataset.readonly).toBe('true')
  })

  it('does not repeat the owner lookup on streaming flushes', () => {
    mountBoundary(atom<string | null>('stored-beta'))
    const lookups = vi.mocked(tileOwnerRoute).mock.calls.length
    const enrichCalls = vi.mocked(enrichSessionOwnerRoute).mock.calls.length

    expect(screen.getByTestId('scope').dataset.profile).toBe('beta')

    streamFlushes(5)

    expect(vi.mocked(tileOwnerRoute).mock.calls.length).toBe(lookups)
    expect(vi.mocked(enrichSessionOwnerRoute).mock.calls.length).toBe(enrichCalls)
    expect(screen.getByTestId('scope').dataset.profile).toBe('beta')
  })

  it('re-resolves the owner when the session lists change', () => {
    mountBoundary(atom<string | null>('stored-beta'))

    act(() => $sessions.set([makeSessionInfo({ id: 'stored-beta', message_count: 1, profile: 'alpha' })]))

    expect(screen.getByTestId('scope').dataset.profile).toBe('alpha')
  })

  it('names the chat from the route owner when no list row or hint knows it yet', () => {
    // A chat opened from another profile keeps the active gateway profile.
    // Its route names that chat's owner before its row lands in the loaded
    // page — and a hidden chat never gets a row at all.
    $sessions.set([])
    mountBoundary(atom<string | null>('stored-beta'), undefined, { connectionId: 'local', profile: 'beta' })

    expect(screen.getByTestId('scope').dataset.connection).toBe('local')
    expect(screen.getByTestId('scope').dataset.profile).toBe('beta')
  })

  it('says when the owner is only a profile, never for an exact route or a hint', () => {
    const only = () => screen.getByTestId('scope').dataset.profileonly
    mountBoundary(atom<string | null>('stored-beta'))
    expect(only()).toBe('true')
    cleanup()

    mountBoundary(atom<string | null>('stored-beta'), undefined, { connectionId: 'local', profile: 'beta' })
    expect(only()).toBe('false')
    cleanup()

    setSessionOwnerHint('stored-beta', { connectionId: 'local', profile: 'beta' })
    mountBoundary(atom<string | null>('stored-beta'))
    expect(only()).toBe('false')
  })

  describe('a chat no list, route or hint names: archived, or a delegate child, opened by id', () => {
    const LOCAL_JOB = '0a1b2c3d4e5f'
    const api = vi.fn(async (request: { method?: string; path: string }): Promise<unknown> =>
      request.method === 'DELETE' ? { ok: true } : request.path.startsWith('/api/cron/jobs?') ? [{ id: LOCAL_JOB }] : {}
    )
    const deletes = () => api.mock.calls.map(([request]) => request).filter(request => request.method === 'DELETE')

    const mountUndo = (
      owner: SessionOwnerScope,
      { routeOwner, scope }: { routeOwner?: BoundaryOwner; scope?: ComposerScope } = {}
    ) => {
      const queryClient = new QueryClient()
      const $rows = atom(true)
      const view = { ...PRIMARY_SESSION_VIEW, $messages, $runtimeId: atom('runtime'), $storedId: atom('stored-1') }
      $sessionStates.set({ runtime: { ...createClientSessionState('stored-1'), owner } })

      const Rows = () => (useStore($rows) ? <CronUndoAction jobId={LOCAL_JOB} /> : null)

      const chat = (
        <SessionViewProvider value={view as never}>
          <ChatRuntimeBoundary
            busy={false}
            onCancel={vi.fn()}
            onEdit={vi.fn()}
            onReload={vi.fn()}
            onThreadMessagesChange={vi.fn()}
            routeOwner={routeOwner}
            suppressMessages
          >
            <ScopeProbe />
            <Rows />
          </ChatRuntimeBoundary>
        </SessionViewProvider>
      )

      render(
        <QueryClientProvider client={queryClient}>
          {scope ? <ComposerScopeProvider value={scope}>{chat}</ComposerScopeProvider> : chat}
        </QueryClientProvider>
      )

      return $rows
    }

    /** The agent "+" on Studio: a new tile there takes the foreground, and its copy of this chat may be known. */
    const focusStudio = (copyKnown: boolean) =>
      act(() => {
        $activeGatewayProfile.set('beta')
        setConnection({ connectionId: 'studio', mode: 'remote', registryScoped: true } as never)

        if (copyKnown) {
          setSessionOwnerHint('stored-1', { connectionId: 'studio', profile: 'beta' })
        }
      })

    beforeEach(() => {
      api.mockClear()
      vi.stubGlobal('hermesDesktop', { api, connections: { list: vi.fn() } })
      $primaryGatewayRoute.set({ connectionId: 'local', mode: 'local' })
      $sessions.set([])
    })

    afterEach(() => {
      vi.unstubAllGlobals()
      $sessionStates.set({})
      $primaryGatewayRoute.set({ connectionId: null, mode: null })
      _resetSessionOwnerHintsForTests({ storage: true })
    })

    it.each<[string, SessionOwnerScope, string | undefined, boolean]>([
      ['a bare profile', 'beta', undefined, false],
      ['a bare profile, its copy known on the focused machine', 'beta', undefined, true],
      ['an exact route', { connectionId: 'laptop', profile: 'beta' }, 'laptop', true]
    ])('Undo stays on the resumed owner after another machine takes focus: %s', async (_what, owner, sent, copyKnown) => {
      const $rows = mountUndo(owner)
      focusStudio(copyKnown)
      act(() => $rows.set(false))
      act(() => $rows.set(true))
      fireEvent.click(screen.getByRole('button', { name: 'Undo' }))
      await waitFor(() => expect(screen.getByText('Removed')).toBeTruthy())

      expect(deletes()).toHaveLength(1)
      expect(deletes()[0]).toMatchObject({ profile: 'beta' })
      expect((deletes()[0] as { connectionId?: string }).connectionId).toBe(sent)
      // Only this chat's job store was read: no session lookup, nothing on the focused machine.
      expect(api.mock.calls.every(([request]) => request.path.startsWith('/api/cron/jobs'))).toBe(true)
      expect(api.mock.calls.every(([request]) => (request as { connectionId?: string }).connectionId === sent)).toBe(true)
    })

    it('keeps the opened route ahead of the resumed owner, and the resumed owner ahead of a tile guess', () => {
      const scope = () => ({ ...screen.getByTestId('scope').dataset })
      mountUndo('beta', { routeOwner: { connectionId: 'studio', profile: 'alpha' } })
      expect(scope()).toMatchObject({ connection: 'studio', profile: 'alpha', profileonly: 'false' })
      cleanup()

      mountUndo('beta', { scope: { ...MAIN_COMPOSER_SCOPE, connectionId: 'studio', displayProfile: 'studio-alias', profile: 'alpha', target: 'tile:t1' } })
      expect(scope().displayProfile).toBe('')
      expect(scope()).toMatchObject({ connection: 'local', profile: 'beta', profileonly: 'true' })
    })

    it('keeps the matching primary tile backend target when resuming its display alias', () => {
      mountUndo('neo-alias', {
        scope: { ...MAIN_COMPOSER_SCOPE, connectionId: 'local', displayProfile: 'neo-alias', profile: 'default', target: 'tile:t1' }
      })
      expect(screen.getByTestId('scope').dataset).toMatchObject({
        connection: 'local', displayProfile: 'neo-alias', profile: 'default', profileonly: 'false'
      })
    })

    it('never uses the owner of another chat still bound to the surface', () => {
      mountUndo('beta')
      act(() => $sessionStates.set({ runtime: { ...createClientSessionState('stored-other'), owner: 'beta' } }))
      expect(screen.getByTestId('scope').dataset.profile).toBe('')
    })
  })

  it('skips the owner lookup for a tile whose scope already names its agent', () => {
    $sessionStates.set({
      runtime: {
        owner: { connectionId: 'local', profile: 'remote-beta' },
        storedSessionId: 'stored-beta'
      } as never
    })

    mountBoundary(atom<string | null>('stored-beta'), {
      ...MAIN_COMPOSER_SCOPE,
      connectionId: 'local',
      profile: 'remote-beta',
      target: 'tile:t1'
    })

    streamFlushes(3)

    expect(screen.getByTestId('scope').dataset.profile).toBe('remote-beta')
    expect(tileOwnerRoute).not.toHaveBeenCalled()
    expect(enrichSessionOwnerRoute).not.toHaveBeenCalled()
  })

  it('does not hijack main composerScope to another gateway on bare sessionId collision when owner hint misses', () => {
    $activeGatewayProfile.set('bot-b')
    $activeProfile.set('bot-b')
    setConnection({ connectionId: 'local', mode: 'local' } as never)
    $sessions.set([makeSessionInfo({ connection_id: 'gateway-A', id: 'shared-id', profile: 'bot-a' })])
    $sessionTiles.set([
      {
        ownerRoute: { connectionId: 'gateway-A', profile: 'bot-a' },
        runtimeId: 'rt-foreign',
        storedSessionId: 'shared-id'
      } as never
    ])

    mountBoundary(atom<string | null>('shared-id'))

    const scope = screen.getByTestId('scope')
    expect(scope.dataset.connection).toBe('')
    expect(scope.dataset.profile).toBe('')
  })

  it('prefers the active connection row over an earlier colliding row from another gateway', () => {
    $activeGatewayProfile.set('alpha')
    $activeProfile.set('alpha')
    setConnection({ connectionId: 'local', mode: 'local' } as never)
    $sessions.set([
      makeSessionInfo({ connection_id: 'gateway-A', id: 'shared-id', profile: 'bot-a' }),
      makeSessionInfo({ connection_id: 'local', id: 'shared-id', profile: 'beta' })
    ])

    mountBoundary(atom<string | null>('shared-id'))

    const scope = screen.getByTestId('scope')
    expect(scope.dataset.connection).toBe('local')
    expect(scope.dataset.profile).toBe('beta')
  })

  it('publishes backend targetProfile for routing while keeping displayProfile for aliased remote roster naming', () => {
    $activeGatewayProfile.set('default')
    $activeProfile.set('default')
    setConnection({ connectionId: 'remote-vps', mode: 'remote' } as never)
    $profiles.set([
      { bot_title: 'Neo', display_name: 'Neo Alias', is_default: false, name: 'neo-alias' },
      { display_name: 'Default', is_default: true, name: 'default' }
    ] as never)
    setSessionOwnerHint('aliased-chat', {
      connectionId: 'remote-vps',
      mode: 'remote',
      profile: 'neo-alias',
      targetProfile: 'default'
    })
    $sessions.set([])

    mountBoundary(atom<string | null>('aliased-chat'))

    const scope = screen.getByTestId('scope')
    expect(scope.dataset.connection).toBe('remote-vps')
    expect(scope.dataset.profile).toBe('default')
    expect(scope.dataset.displayProfile).toBe('neo-alias')
    expect(scope.dataset.agent).toBe('Neo')

    // Adding an alias-tagged list row (as fetched sessions stamp `ownerRoute.profile`)
    // must NOT replace the backend `targetProfile` with the display alias.
    act(() => {
      $sessions.set([makeSessionInfo({ connection_id: 'remote-vps', id: 'aliased-chat', profile: 'neo-alias' })])
    })

    expect(screen.getByTestId('scope').dataset.connection).toBe('remote-vps')
    expect(screen.getByTestId('scope').dataset.profile).toBe('default')
    expect(screen.getByTestId('scope').dataset.displayProfile).toBe('neo-alias')
    expect(screen.getByTestId('scope').dataset.agent).toBe('Neo')

    // Adding a target-tagged list row must NOT drop the display alias either.
    act(() => {
      $sessions.set([makeSessionInfo({ connection_id: 'remote-vps', id: 'aliased-chat', profile: 'default' })])
    })

    expect(screen.getByTestId('scope').dataset.connection).toBe('remote-vps')
    expect(screen.getByTestId('scope').dataset.profile).toBe('default')
    expect(screen.getByTestId('scope').dataset.displayProfile).toBe('neo-alias')
    expect(screen.getByTestId('scope').dataset.agent).toBe('Neo')

    // A second unrelated hint on the SAME connection must NOT hide the matching alias hint
    // when the alias-tagged row names `neo-alias` — nor when an untagged primary row names it.
    act(() => {
      setSessionOwnerHint('aliased-chat', { connectionId: 'remote-vps', mode: 'remote', profile: 'other-bot' })
      $sessions.set([makeSessionInfo({ connection_id: 'remote-vps', id: 'aliased-chat', profile: 'neo-alias' })])
    })

    expect(screen.getByTestId('scope').dataset.connection).toBe('remote-vps')
    expect(screen.getByTestId('scope').dataset.profile).toBe('default')
    expect(screen.getByTestId('scope').dataset.displayProfile).toBe('neo-alias')
    expect(screen.getByTestId('scope').dataset.agent).toBe('Neo')

    act(() => {
      $primaryGatewayRoute.set({ connectionId: 'remote-vps', mode: 'remote' })
      $sessions.set([makeSessionInfo({ id: 'aliased-chat', profile: 'neo-alias' })])
    })

    expect(screen.getByTestId('scope').dataset.connection).toBe('remote-vps')
    expect(screen.getByTestId('scope').dataset.profile).toBe('default')
    expect(screen.getByTestId('scope').dataset.displayProfile).toBe('neo-alias')
    expect(screen.getByTestId('scope').dataset.agent).toBe('Neo')
  })

  it('keeps an untagged primary row profile ahead of an unrelated hint on the same connection, including default rows', () => {
    $activeGatewayProfile.set('alpha')
    $activeProfile.set('alpha')
    setConnection({ connectionId: 'local', mode: 'local' } as never)
    $primaryGatewayRoute.set({ connectionId: 'local', mode: 'local' })
    setSessionOwnerHint('stored-beta', { connectionId: 'local', profile: 'gamma' })
    $sessions.set([makeSessionInfo({ id: 'stored-beta', profile: 'beta' })])

    mountBoundary(atom<string | null>('stored-beta'))

    expect(screen.getByTestId('scope').dataset.profile).toBe('beta')

    // Even when the row and foreground are both 'default', a same-connection hint for 'gamma'
    // without targetProfile must NOT hijack 'default' to 'gamma'.
    cleanup()
    $activeGatewayProfile.set('default')
    $activeProfile.set('default')
    setSessionOwnerHint('stored-default', { connectionId: 'local', profile: 'gamma' })
    $sessions.set([makeSessionInfo({ id: 'stored-default', profile: 'default' })])

    mountBoundary(atom<string | null>('stored-default'))

    expect(screen.getByTestId('scope').dataset.profile).toBe('default')
  })

  it('preserves unscoped useChatOwner callers on target-tagged rows when an alias hint also exists', () => {
    setSessionOwnerHint('tagged-default', {
      connectionId: 'remote-vps',
      mode: 'remote',
      profile: 'neo-alias',
      targetProfile: 'default'
    })
    $sessions.set([makeSessionInfo({ connection_id: 'remote-vps', id: 'tagged-default', profile: 'default' })])

    function UnscopedOwnerProbe() {
      const owner = useChatOwner('tagged-default')

      return <div data-profile={owner.profile ?? ''} data-testid="unscoped-owner" />
    }

    render(<UnscopedOwnerProbe />)

    expect(screen.getByTestId('unscoped-owner').dataset.profile).toBe('default')
  })

  it('does not reinterpret a confirmed bound runtime targetProfile through another hint for history reads', async () => {
    const api = vi.fn().mockResolvedValue({
      messages: [],
      pagination: { has_newer: false, has_older: false, limit: 120, offset: 0, order: 'oldest', returned: 0 },
      session_id: 'confirmed-target'
    })
    Object.defineProperty(window, 'hermesDesktop', { configurable: true, value: { api } })

    $activeGatewayProfile.set('alpha')
    $activeProfile.set('alpha')
    setConnection({ connectionId: 'local', mode: 'local' } as never)
    setSessionOwnerHint('confirmed-target', {
      connectionId: 'remote-vps',
      mode: 'remote',
      profile: 'default',
      targetProfile: 'other'
    })
    $sessionStates.set({
      'rt-confirmed-target': {
        owner: { connectionId: 'remote-vps', mode: 'remote', profile: 'neo-alias', targetProfile: 'default' },
        storedSessionId: 'confirmed-target'
      } as never
    })

    let revealRow!: (rowId: number, signal: AbortSignal) => Promise<null | string>

    function BoundHistoryProbe() {
      const windowCtx = useTranscriptWindow()
      revealRow = windowCtx.revealRow!

      return null
    }

    const view = {
      ...PRIMARY_SESSION_VIEW,
      $messages,
      $runtimeId: atom<string | null>('rt-confirmed-target'),
      $storedId: atom<string | null>('confirmed-target')
    }

    render(
      <SessionViewProvider value={view}>
        <ChatRuntimeBoundary
          busy={false}
          onCancel={vi.fn()}
          onEdit={vi.fn()}
          onReload={vi.fn()}
          onThreadMessagesChange={vi.fn()}
          suppressMessages={false}
        >
          <ScopeProbe />
          <BoundHistoryProbe />
        </ChatRuntimeBoundary>
      </SessionViewProvider>
    )

    expect(screen.getByTestId('scope').dataset.profile).toBe('default')

    await act(async () => {
      await revealRow(1, new AbortController().signal)
    })

    expect(api).toHaveBeenCalled()
    expect(String(api.mock.calls[0]?.[0]?.path ?? '')).toContain('profile=default')
    expect(String(api.mock.calls[0]?.[0]?.path ?? '')).not.toContain('profile=other')
    Reflect.deleteProperty(window, 'hermesDesktop')
  })

  it('enriches a bound runtime owner from a tagged row (no targetProfile) with the matching alias hint', () => {
    $activeGatewayProfile.set('default')
    $activeProfile.set('default')
    setConnection({ connectionId: 'remote-vps', mode: 'remote' } as never)
    setSessionOwnerHint('bound-alias-chat', {
      connectionId: 'remote-vps',
      mode: 'remote',
      profile: 'neo-alias',
      targetProfile: 'default'
    })
    $sessionStates.set({
      'rt-row-bound': {
        owner: { connectionId: 'remote-vps', profile: 'neo-alias' },
        storedSessionId: 'bound-alias-chat'
      } as never
    })

    mountBoundary(atom<string | null>('bound-alias-chat'), undefined, 'rt-row-bound')

    expect(screen.getByTestId('scope').dataset.connection).toBe('remote-vps')
    expect(screen.getByTestId('scope').dataset.profile).toBe('default')
    expect(screen.getByTestId('scope').dataset.displayProfile).toBe('neo-alias')
  })

  it('routes split tile composer and history through enriched backend targetProfile without re-enriching confirmed targets', async () => {
    const api = vi.fn().mockResolvedValue({
      messages: [],
      pagination: { has_newer: false, has_older: false, limit: 120, offset: 0, order: 'oldest', returned: 0 },
      session_id: 'tile-alias-chat'
    })
    Object.defineProperty(window, 'hermesDesktop', { configurable: true, value: { api } })

    $activeGatewayProfile.set('default')
    $activeProfile.set('default')
    setConnection({ connectionId: 'remote-vps', mode: 'remote' } as never)
    setSessionOwnerHint('tile-alias-chat', {
      connectionId: 'remote-vps',
      mode: 'remote',
      profile: 'neo-alias',
      targetProfile: 'default'
    })
    const rows = [makeSessionInfo({ connection_id: 'remote-vps', id: 'tile-alias-chat', profile: 'neo-alias' })]
    const enrichedTileOwner = enrichSessionOwnerRoute(
      'tile-alias-chat',
      tileOwnerRoute([], rows, 'tile-alias-chat'),
      0
    )

    expect(enrichedTileOwner?.targetProfile).toBe('default')
    expect(enrichedTileOwner?.profile).toBe('neo-alias')
    vi.mocked(tileOwnerRoute).mockClear()
    vi.mocked(enrichSessionOwnerRoute).mockClear()

    let revealRow!: (rowId: number, signal: AbortSignal) => Promise<null | string>

    function TileHistoryProbe() {
      const windowCtx = useTranscriptWindow()
      revealRow = windowCtx.revealRow!

      return null
    }

    const view = {
      ...PRIMARY_SESSION_VIEW,
      $messages,
      $runtimeId: atom<string | null>('rt-tile'),
      $storedId: atom<string | null>('tile-alias-chat')
    }

    render(
      <ComposerScopeProvider
        value={{
          ...MAIN_COMPOSER_SCOPE,
          connectionId: enrichedTileOwner?.connectionId,
          displayProfile:
            enrichedTileOwner?.targetProfile && enrichedTileOwner.profile !== enrichedTileOwner.targetProfile
              ? enrichedTileOwner.profile
              : undefined,
          profile: enrichedTileOwner?.targetProfile || enrichedTileOwner?.profile,
          target: 'tile:tile-alias-chat'
        }}
      >
        <SessionViewProvider value={view}>
          <ChatRuntimeBoundary
            busy={false}
            onCancel={vi.fn()}
            onEdit={vi.fn()}
            onReload={vi.fn()}
            onThreadMessagesChange={vi.fn()}
            suppressMessages={false}
          >
            <ScopeProbe />
            <TileHistoryProbe />
          </ChatRuntimeBoundary>
        </SessionViewProvider>
      </ComposerScopeProvider>
    )

    expect(tileOwnerRoute).not.toHaveBeenCalled()

    await act(async () => {
      await revealRow(1, new AbortController().signal)
    })

    expect(api).toHaveBeenCalled()
    expect(String(api.mock.calls[0]?.[0]?.path ?? '')).toContain('profile=default')
    expect(api.mock.calls[0]?.[0]?.connectionId).toBe('remote-vps')

    // A split tile whose explicit profile and targetProfile both name 'work' must stay on 'work'
    // for BOTH composer and history even if an unrelated same-connection hint maps 'work' -> 'other'.
    cleanup()
    api.mockClear()
    setSessionOwnerHint('tile-work-chat', {
      connectionId: 'remote-vps',
      mode: 'remote',
      profile: 'work',
      targetProfile: 'other'
    })
    const workView = {
      ...PRIMARY_SESSION_VIEW,
      $messages,
      $runtimeId: atom<string | null>('rt-tile-work'),
      $storedId: atom<string | null>('tile-work-chat')
    }
    render(
      <ComposerScopeProvider
        value={{
          ...MAIN_COMPOSER_SCOPE,
          connectionId: 'remote-vps',
          profile: 'work',
          target: 'tile:tile-work-chat'
        }}
      >
        <SessionViewProvider value={workView}>
          <ChatRuntimeBoundary
            busy={false}
            onCancel={vi.fn()}
            onEdit={vi.fn()}
            onReload={vi.fn()}
            onThreadMessagesChange={vi.fn()}
            suppressMessages={false}
          >
            <ScopeProbe />
            <TileHistoryProbe />
          </ChatRuntimeBoundary>
        </SessionViewProvider>
      </ComposerScopeProvider>
    )

    expect(screen.getByTestId('scope').dataset.profile).toBe('work')

    await act(async () => {
      await revealRow(1, new AbortController().signal)
    })

    expect(api).toHaveBeenCalled()
    expect(String(api.mock.calls[0]?.[0]?.path ?? '')).toContain('profile=work')
    expect(String(api.mock.calls[0]?.[0]?.path ?? '')).not.toContain('profile=other')

    cleanup()

    // Exact alias match (`neo -> default`) wins even when another hint on the same connection
    // uses `neo` as its targetProfile (`other -> neo`).
    setSessionOwnerHint('alias-tie-chat', {
      connectionId: 'remote-vps',
      mode: 'remote',
      profile: 'neo',
      targetProfile: 'default'
    })
    setSessionOwnerHint('alias-tie-chat', {
      connectionId: 'remote-vps',
      mode: 'remote',
      profile: 'other',
      targetProfile: 'neo'
    })
    const tied = enrichSessionOwnerRoute('alias-tie-chat', { connectionId: 'remote-vps', profile: 'neo' }, 0)
    expect(tied?.profile).toBe('neo')
    expect(tied?.targetProfile).toBe('default')

    Reflect.deleteProperty(window, 'hermesDesktop')
  })

  it('keeps composer and history on the bound profile for a legacy remote connection without a registry connectionId', async () => {
    const api = vi.fn().mockImplementation(async (req: { path?: string }) => {
      if (String(req.path ?? '').includes('/timeline')) {
        return {
          entries: [
            { preview: 'first', row_id: 1 },
            { preview: 'second', row_id: 5 }
          ],
          pagination: { has_more: false, next_cursor: null }
        }
      }

      return {
        messages: [
          { content: 'hello', id: 5, role: 'user', row_id: 5 },
          { content: 'world', id: 6, role: 'assistant', row_id: 6 }
        ],
        pagination: { has_newer: false, has_older: true, limit: 120, offset: 5, order: 'oldest', returned: 2 },
        session_id: 'legacy-remote-chat'
      }
    })
    Object.defineProperty(window, 'hermesDesktop', { configurable: true, value: { api } })

    $activeGatewayProfile.set('viewer')
    $activeProfile.set('viewer')
    setConnection({ mode: 'remote' } as never)
    // Even a foreign same-id hint on a registry gateway with the SAME profile name ('work')
    // must NOT attach its connectionId to this connectionless bound remote history read OR
    // its "Show earlier" timeline-index lookup.
    setSessionOwnerHint('legacy-remote-chat', { connectionId: 'registry-B', mode: 'remote', profile: 'work' })
    $sessionStates.set({
      'rt-legacy-remote': {
        owner: 'work',
        storedSessionId: 'legacy-remote-chat'
      } as never
    })

    let revealRow!: (rowId: number, signal: AbortSignal) => Promise<null | string>
    let expandWindow!: () => void | Promise<boolean>
    let loadRail!: () => Promise<void>

    function LegacyHistoryProbe() {
      const windowCtx = useTranscriptWindow()
      const rail = useTimelineHistory()
      revealRow = windowCtx.revealRow!
      expandWindow = () => windowCtx.expandWindow()
      loadRail = () => rail.loadMore()

      return null
    }

    const view = {
      ...PRIMARY_SESSION_VIEW,
      $messages,
      $runtimeId: atom<string | null>('rt-legacy-remote'),
      $storedId: atom<string | null>('legacy-remote-chat')
    }

    render(
      <SessionViewProvider value={view}>
        <ChatRuntimeBoundary
          busy={false}
          onCancel={vi.fn()}
          onEdit={vi.fn()}
          onReload={vi.fn()}
          onThreadMessagesChange={vi.fn()}
          suppressMessages={false}
        >
          <ScopeProbe />
          <LegacyHistoryProbe />
        </ChatRuntimeBoundary>
      </SessionViewProvider>
    )

    expect(screen.getByTestId('scope').dataset.profile).toBe('work')

    await act(async () => {
      await revealRow(5, new AbortController().signal)
    })

    expect(api).toHaveBeenCalled()
    expect(String(api.mock.calls[0]?.[0]?.path ?? '')).toContain('profile=work')
    expect(String(api.mock.calls[0]?.[0]?.path ?? '')).not.toContain('profile=viewer')
    expect(api.mock.calls[0]?.[0]?.connectionId).toBeUndefined()

    await act(async () => {
      await expandWindow()
      await loadRail()
    })

    const timelineCalls = api.mock.calls.filter((call: Array<{ path?: string; connectionId?: string }>) =>
      String(call[0]?.path ?? '').includes('/timeline')
    )
    expect(timelineCalls.length).toBeGreaterThan(0)
    for (const timelineCall of timelineCalls) {
      expect(timelineCall[0]?.connectionId).toBeUndefined()
      expect(String(timelineCall[0]?.path ?? '')).toContain('profile=work')
    }
    Reflect.deleteProperty(window, 'hermesDesktop')
  })

  it('keeps a primary-bound string runtime owner pinned to primaryConnectionId when foreground switches to another gateway', async () => {
    const api = vi.fn().mockResolvedValue({
      messages: [],
      pagination: { has_newer: false, has_older: false, limit: 120, offset: 0, order: 'oldest', returned: 0 },
      session_id: 'primary-string-chat'
    })
    Object.defineProperty(window, 'hermesDesktop', { configurable: true, value: { api } })

    $activeGatewayProfile.set('default')
    $activeProfile.set('default')
    $primaryGatewayRoute.set({ connectionId: 'local', mode: 'local' })
    setConnection({ connectionId: 'remote-B', mode: 'remote' } as never)
    $sessionStates.set({
      'rt-primary-string': {
        owner: 'work',
        storedSessionId: 'primary-string-chat'
      } as never
    })

    let revealRow!: (rowId: number, signal: AbortSignal) => Promise<null | string>

    function PrimaryHistoryProbe() {
      const windowCtx = useTranscriptWindow()
      revealRow = windowCtx.revealRow!

      return null
    }

    const view = {
      ...PRIMARY_SESSION_VIEW,
      $messages,
      $runtimeId: atom<string | null>('rt-primary-string'),
      $storedId: atom<string | null>('primary-string-chat')
    }

    render(
      <SessionViewProvider value={view}>
        <ChatRuntimeBoundary
          busy={false}
          onCancel={vi.fn()}
          onEdit={vi.fn()}
          onReload={vi.fn()}
          onThreadMessagesChange={vi.fn()}
          suppressMessages={false}
        >
          <ScopeProbe />
          <PrimaryHistoryProbe />
        </ChatRuntimeBoundary>
      </SessionViewProvider>
    )

    expect(screen.getByTestId('scope').dataset.connection).toBe('local')
    expect(screen.getByTestId('scope').dataset.profile).toBe('work')

    await act(async () => {
      await revealRow(1, new AbortController().signal)
    })

    expect(api).toHaveBeenCalled()
    expect(api.mock.calls[0]?.[0]?.connectionId).toBe('local')
    expect(String(api.mock.calls[0]?.[0]?.path ?? '')).toContain('profile=work')

    // A string-bound runtime carrying a display alias enriches to the backend targetProfile
    // via a matching primary-gateway owner hint.
    cleanup()
    $primaryGatewayRoute.set({ connectionId: 'remote-vps', mode: 'remote' })
    setConnection({ connectionId: 'remote-vps', mode: 'remote' } as never)
    setSessionOwnerHint('string-alias-chat', {
      connectionId: 'remote-vps',
      mode: 'remote',
      profile: 'neo-alias',
      targetProfile: 'default'
    })
    $sessionStates.set({
      'rt-string-alias': {
        owner: 'neo-alias',
        storedSessionId: 'string-alias-chat'
      } as never
    })
    render(
      <SessionViewProvider
        value={{
          ...PRIMARY_SESSION_VIEW,
          $messages,
          $runtimeId: atom<string | null>('rt-string-alias'),
          $storedId: atom<string | null>('string-alias-chat')
        }}
      >
        <ChatRuntimeBoundary
          busy={false}
          onCancel={vi.fn()}
          onEdit={vi.fn()}
          onReload={vi.fn()}
          onThreadMessagesChange={vi.fn()}
          suppressMessages={false}
        >
          <ScopeProbe />
        </ChatRuntimeBoundary>
      </SessionViewProvider>
    )
    expect(screen.getByTestId('scope').dataset.connection).toBe('remote-vps')
    expect(screen.getByTestId('scope').dataset.profile).toBe('default')
    expect(screen.getByTestId('scope').dataset.displayProfile).toBe('neo-alias')

    // On a local primary without a populated $primaryGatewayRoute registry entry, a
    // string-bound runtime still matches its recorded `local/work` truncated tail so
    // "Show earlier" stays available.
    cleanup()
    $primaryGatewayRoute.set({ connectionId: null, mode: null })
    setConnection({ mode: 'local' } as never)
    recordTranscriptTail(
      'local-tail-chat',
      {
        messages: [{ content: 'hi', id: 10, role: 'user', row_id: 10 }],
        pagination: { has_more: true, limit: 120, next_cursor: 'cursor-10', offset: 10, order: 'latest', returned: 1 }
      },
      { connectionId: 'local', profile: 'work' }
    )
    $sessionStates.set({
      'rt-local-tail': {
        owner: 'work',
        storedSessionId: 'local-tail-chat'
      } as never
    })

    function OlderProbe() {
      const { olderAvailable } = useTranscriptWindow()

      return <div data-older={String(olderAvailable)} data-testid="older-available" />
    }

    render(
      <SessionViewProvider
        value={{
          ...PRIMARY_SESSION_VIEW,
          $messages,
          $runtimeId: atom<string | null>('rt-local-tail'),
          $storedId: atom<string | null>('local-tail-chat')
        }}
      >
        <ChatRuntimeBoundary
          busy={false}
          onCancel={vi.fn()}
          onEdit={vi.fn()}
          onReload={vi.fn()}
          onThreadMessagesChange={vi.fn()}
          suppressMessages={false}
        >
          <OlderProbe />
        </ChatRuntimeBoundary>
      </SessionViewProvider>
    )
    expect(screen.getByTestId('older-available').dataset.older).toBe('true')

    // A connectionless tile scope (`parentScope.profile` set, no `parentScope.connectionId`)
    // must NOT adopt an unrelated foreground gateway for its history or timeline reads — even
    // when the foreground REST scope (`$apiRequestScope`) points to `remote-B`.
    cleanup()
    api.mockClear()
    $primaryGatewayRoute.set({ connectionId: null, mode: null })
    setConnection({ connectionId: 'remote-B', mode: 'remote' } as never)
    setApiRequestConnection('remote-B')
    render(
      <ComposerScopeProvider value={{ ...MAIN_COMPOSER_SCOPE, profile: 'work', target: 'tile:connectionless' }}>
        <SessionViewProvider
          value={{
            ...PRIMARY_SESSION_VIEW,
            $messages,
            $runtimeId: atom<string | null>('rt-tile-connectionless'),
            $storedId: atom<string | null>('connectionless-tile-chat')
          }}
        >
          <ChatRuntimeBoundary
            busy={false}
            onCancel={vi.fn()}
            onEdit={vi.fn()}
            onReload={vi.fn()}
            onThreadMessagesChange={vi.fn()}
            suppressMessages={false}
          >
            <PrimaryHistoryProbe />
          </ChatRuntimeBoundary>
        </SessionViewProvider>
      </ComposerScopeProvider>
    )
    await act(async () => {
      await revealRow(1, new AbortController().signal)
    })
    expect(api).toHaveBeenCalled()
    expect(api.mock.calls[0]?.[0]?.connectionId).toBeUndefined()
    expect(String(api.mock.calls[0]?.[0]?.path ?? '')).toContain('profile=work')

    // Local primary lacking a registry connectionId (`{ connectionId: null, mode: 'local' }`)
    // while `remote-B` is foregrounded must NOT adopt an untagged primary row (`local-bot`).
    cleanup()
    $primaryGatewayRoute.set({ connectionId: null, mode: 'local' })
    setConnection({ connectionId: 'remote-B', mode: 'remote' } as never)
    $activeGatewayProfile.set('viewer')
    $activeProfile.set('viewer')
    $sessions.set([makeSessionInfo({ id: 'untagged-local-row', profile: 'local-bot' })])
    render(
      <SessionViewProvider
        value={{
          ...PRIMARY_SESSION_VIEW,
          $messages,
          $runtimeId: atom<string | null>('rt-remote-foreground'),
          $storedId: atom<string | null>('untagged-local-row')
        }}
      >
        <ChatRuntimeBoundary
          busy={false}
          onCancel={vi.fn()}
          onEdit={vi.fn()}
          onReload={vi.fn()}
          onThreadMessagesChange={vi.fn()}
          suppressMessages={false}
        >
          <ScopeProbe />
        </ChatRuntimeBoundary>
      </SessionViewProvider>
    )
    expect(screen.getByTestId('scope').dataset.profile).not.toBe('local-bot')

    // Legacy remote primary lacking a registry connectionId (`{ connectionId: null, mode: 'remote' }`)
    // while `remote-B` is foregrounded must NOT adopt an untagged primary row (`on-primary`).
    cleanup()
    $primaryGatewayRoute.set({ connectionId: null, mode: 'remote' })
    setConnection({ connectionId: 'remote-B', mode: 'remote' } as never)
    $activeGatewayProfile.set('viewer')
    $activeProfile.set('viewer')
    $sessions.set([makeSessionInfo({ id: 'untagged-remote-primary-row', profile: 'on-primary' })])
    render(
      <SessionViewProvider
        value={{
          ...PRIMARY_SESSION_VIEW,
          $messages,
          $runtimeId: atom<string | null>('rt-remote-b-fg'),
          $storedId: atom<string | null>('untagged-remote-primary-row')
        }}
      >
        <ChatRuntimeBoundary
          busy={false}
          onCancel={vi.fn()}
          onEdit={vi.fn()}
          onReload={vi.fn()}
          onThreadMessagesChange={vi.fn()}
          suppressMessages={false}
        >
          <ScopeProbe />
        </ChatRuntimeBoundary>
      </SessionViewProvider>
    )
    expect(screen.getByTestId('scope').dataset.profile).not.toBe('on-primary')

    // Missing `$primaryGatewayRoute` (`{ connectionId: null, mode: null }`) while remote `remote-B`
    // is foregrounded must NOT adopt an untagged primary row (`primary-worker`).
    cleanup()
    $primaryGatewayRoute.set({ connectionId: null, mode: null })
    setConnection({ connectionId: 'remote-B', mode: 'remote' } as never)
    $activeGatewayProfile.set('viewer')
    $activeProfile.set('viewer')
    $sessions.set([makeSessionInfo({ id: 'untagged-missing-primary', profile: 'primary-worker' })])
    render(
      <SessionViewProvider
        value={{
          ...PRIMARY_SESSION_VIEW,
          $messages,
          $runtimeId: atom<string | null>('rt-missing-primary'),
          $storedId: atom<string | null>('untagged-missing-primary')
        }}
      >
        <ChatRuntimeBoundary
          busy={false}
          onCancel={vi.fn()}
          onEdit={vi.fn()}
          onReload={vi.fn()}
          onThreadMessagesChange={vi.fn()}
          suppressMessages={false}
        >
          <ScopeProbe />
        </ChatRuntimeBoundary>
      </SessionViewProvider>
    )
    expect(screen.getByTestId('scope').dataset.profile).not.toBe('primary-worker')

    // Connectionless primary-bound runtime (`work`) with foreground `remote-B` publishes
    // explicit `connectionId: null` so `resolveOwnerNow` (mic-open dictation/voice) never
    // inherits `remote-B` from `$apiRequestScope`.
    cleanup()
    $primaryGatewayRoute.set({ connectionId: null, mode: 'remote' })
    setConnection({ connectionId: 'remote-B', mode: 'remote' } as never)
    setApiRequestConnection('remote-B')
    $sessionStates.set({
      'rt-connectionless-voice': {
        owner: 'work',
        storedSessionId: 'connectionless-voice-chat'
      } as never
    })
    let publishedScope: ComposerScope | undefined

    function VoiceScopeProbe() {
      publishedScope = useComposerScope()

      return null
    }

    render(
      <SessionViewProvider
        value={{
          ...PRIMARY_SESSION_VIEW,
          $messages,
          $runtimeId: atom<string | null>('rt-connectionless-voice'),
          $storedId: atom<string | null>('connectionless-voice-chat')
        }}
      >
        <ChatRuntimeBoundary
          busy={false}
          onCancel={vi.fn()}
          onEdit={vi.fn()}
          onReload={vi.fn()}
          onThreadMessagesChange={vi.fn()}
          suppressMessages={false}
        >
          <VoiceScopeProbe />
        </ChatRuntimeBoundary>
      </SessionViewProvider>
    )
    expect(publishedScope?.connectionId).toBeNull()
    expect(resolveOwnerNow(publishedScope)).toEqual({ connectionId: null, profile: 'work' })

    // Legacy connectionless primary with an untagged `work` row (no bound runtime yet) and
    // a colliding foreign gateway `B` hint for the same ID + profile must keep BOTH composer
    // and `/messages/around` history connectionless (never routing to `B`).
    cleanup()
    api.mockClear()
    $primaryGatewayRoute.set({ connectionId: null, mode: 'remote' })
    setConnection({ mode: 'remote' } as never)
    setApiRequestConnection(null)
    $activeGatewayProfile.set('default')
    $activeProfile.set('default')
    $sessions.set([makeSessionInfo({ id: 'legacy-untagged-collision', profile: 'work' })])
    setSessionOwnerHint('legacy-untagged-collision', {
      connectionId: 'B',
      mode: 'remote',
      profile: 'work'
    })
    render(
      <SessionViewProvider
        value={{
          ...PRIMARY_SESSION_VIEW,
          $messages,
          $runtimeId: atom<string | null>(null),
          $storedId: atom<string | null>('legacy-untagged-collision')
        }}
      >
        <ChatRuntimeBoundary
          busy={false}
          onCancel={vi.fn()}
          onEdit={vi.fn()}
          onReload={vi.fn()}
          onThreadMessagesChange={vi.fn()}
          suppressMessages={false}
        >
          <ScopeProbe />
          <PrimaryHistoryProbe />
        </ChatRuntimeBoundary>
      </SessionViewProvider>
    )
    expect(screen.getByTestId('scope').dataset.profile).toBe('work')
    expect(screen.getByTestId('scope').dataset.connection).toBe('')
    await act(async () => {
      await revealRow(1, new AbortController().signal)
    })
    expect(api).toHaveBeenCalled()
    expect(api.mock.calls[0]?.[0]?.connectionId).toBeUndefined()
    expect(String(api.mock.calls[0]?.[0]?.path ?? '')).toContain('profile=work')

    // Untagged Telegram/messaging row omitting `profile`, with its messaging list served
    // by primary profile `work` and a colliding foreign `B/work` hint, still resolves
    // `work` on both local and legacy remote primary (never dropping to `undefined`).
    cleanup()
    $sessions.set([])
    setMessagingListServer({ connectionId: null, profile: 'work' })
    $messagingSessions.set([makeSessionInfo({ id: 'tg-omitted-profile', profile: undefined, source: 'telegram' })])
    setSessionOwnerHint('tg-omitted-profile', {
      connectionId: 'B',
      mode: 'remote',
      profile: 'work'
    })
    $primaryGatewayRoute.set({ connectionId: 'local', mode: 'local' })
    setConnection({ connectionId: 'local', mode: 'local' } as never)
    render(
      <SessionViewProvider
        value={{
          ...PRIMARY_SESSION_VIEW,
          $messages,
          $runtimeId: atom<string | null>(null),
          $storedId: atom<string | null>('tg-omitted-profile')
        }}
      >
        <ChatRuntimeBoundary
          busy={false}
          onCancel={vi.fn()}
          onEdit={vi.fn()}
          onReload={vi.fn()}
          onThreadMessagesChange={vi.fn()}
          suppressMessages={false}
        >
          <ScopeProbe />
        </ChatRuntimeBoundary>
      </SessionViewProvider>
    )
    expect(screen.getByTestId('scope').dataset.connection).toBe('local')
    expect(screen.getByTestId('scope').dataset.profile).toBe('work')

    cleanup()
    $primaryGatewayRoute.set({ connectionId: null, mode: 'remote' })
    setConnection({ mode: 'remote' } as never)
    render(
      <SessionViewProvider
        value={{
          ...PRIMARY_SESSION_VIEW,
          $messages,
          $runtimeId: atom<string | null>(null),
          $storedId: atom<string | null>('tg-omitted-profile')
        }}
      >
        <ChatRuntimeBoundary
          busy={false}
          onCancel={vi.fn()}
          onEdit={vi.fn()}
          onReload={vi.fn()}
          onThreadMessagesChange={vi.fn()}
          suppressMessages={false}
        >
          <ScopeProbe />
        </ChatRuntimeBoundary>
      </SessionViewProvider>
    )
    expect(screen.getByTestId('scope').dataset.connection).toBe('')
    expect(screen.getByTestId('scope').dataset.profile).toBe('work')

    // Legacy connectionless primary runtime bound to `work` with gateway `B` foregrounded and
    // a colliding foreign `B/work` hint: real `getLatestSessionMessages` hydration (both `'work'`
    // and `{ connectionId: null, profile: 'work' }`) stays on connectionless primary `work`,
    // records the connectionless tail, and exposes "Show earlier"; if that connectionless tail is
    // evicted while `B/work` and `C/other` remain cached, "Show earlier" stays FALSE.
    cleanup()
    clearTranscriptTailPaging()
    api.mockClear()
    $primaryGatewayRoute.set({ connectionId: null, mode: 'remote' })
    setConnection({ connectionId: 'B', mode: 'remote' } as never)
    setApiRequestConnection('B')
    setSessionOwnerHint('legacy-bound-hydration', {
      connectionId: 'B',
      mode: 'remote',
      profile: 'work'
    })
    $sessionStates.set({
      'rt-legacy-bound-hydration': {
        owner: 'work',
        storedSessionId: 'legacy-bound-hydration'
      } as never
    })
    const hydrationPage = {
      messages: Array.from({ length: 120 }, (_, i) => ({
        content: `m${i}`,
        id: i + 1,
        role: 'user' as const,
        row_id: i + 1
      })),
      pagination: { has_more: true, limit: 120, next_cursor: 'c10', offset: 0, order: 'latest' as const, returned: 120 }
    }
    api.mockResolvedValueOnce(hydrationPage)
    await getLatestSessionMessages('legacy-bound-hydration', 'work')
    expect(api.mock.calls[0]?.[0]?.connectionId).toBeUndefined()
    expect(String(api.mock.calls[0]?.[0]?.path ?? '')).toContain('profile=work')

    api.mockClear()
    api.mockResolvedValueOnce(hydrationPage)
    await getLatestSessionMessages('legacy-bound-hydration', { connectionId: null, profile: 'work' })
    expect(api.mock.calls[0]?.[0]?.connectionId).toBeUndefined()
    expect(String(api.mock.calls[0]?.[0]?.path ?? '')).toContain('profile=work')
    setApiRequestConnection(null)
    render(
      <SessionViewProvider
        value={{
          ...PRIMARY_SESSION_VIEW,
          $messages,
          $runtimeId: atom<string | null>('rt-legacy-bound-hydration'),
          $storedId: atom<string | null>('legacy-bound-hydration')
        }}
      >
        <ChatRuntimeBoundary
          busy={false}
          onCancel={vi.fn()}
          onEdit={vi.fn()}
          onReload={vi.fn()}
          onThreadMessagesChange={vi.fn()}
          suppressMessages={false}
        >
          <OlderProbe />
        </ChatRuntimeBoundary>
      </SessionViewProvider>
    )
    expect(screen.getByTestId('older-available').dataset.older).toBe('true')

    // Evicting the connectionless tail while `B/work` and `C/other` remain cached MUST NOT
    // fall over to `B/work` or `C/other`.
    cleanup()
    clearTranscriptTailPaging()
    recordTranscriptTail(
      'legacy-bound-hydration',
      {
        messages: [{ content: 'hi', id: 10, role: 'user', row_id: 10 }],
        pagination: { has_more: true, limit: 120, next_cursor: 'on-B', offset: 10, order: 'latest', returned: 1 }
      },
      { connectionId: 'B', profile: 'work' }
    )
    recordTranscriptTail(
      'legacy-bound-hydration',
      {
        messages: [{ content: 'hi', id: 10, role: 'user', row_id: 10 }],
        pagination: { has_more: true, limit: 120, next_cursor: 'on-C', offset: 10, order: 'latest', returned: 1 }
      },
      { connectionId: 'C', profile: 'other' }
    )
    render(
      <SessionViewProvider
        value={{
          ...PRIMARY_SESSION_VIEW,
          $messages,
          $runtimeId: atom<string | null>('rt-legacy-bound-hydration'),
          $storedId: atom<string | null>('legacy-bound-hydration')
        }}
      >
        <ChatRuntimeBoundary
          busy={false}
          onCancel={vi.fn()}
          onEdit={vi.fn()}
          onReload={vi.fn()}
          onThreadMessagesChange={vi.fn()}
          suppressMessages={false}
        >
          <OlderProbe />
        </ChatRuntimeBoundary>
      </SessionViewProvider>
    )
    expect(screen.getByTestId('older-available').dataset.older).toBe('false')

    // A tagged Telegram row omitting `profile` served by `A/work` resolves `A/work` (not `A/default`),
    // both in ComposerScope AND via `sessionOwnerRouteFromRow` (sidebar tab open), and a connectionless
    // primary lookup MUST NOT adopt `B-only` from gateway B's messaging list server.
    cleanup()
    $sessions.set([])
    const taggedOmittedRow = makeSessionInfo({
      connection_id: 'A',
      id: 'tg-tagged-omitted',
      profile: undefined,
      source: 'telegram'
    })
    $messagingSessions.set([taggedOmittedRow])
    setMessagingListServer({ connectionId: 'A', profile: 'work' })
    expect(sessionOwnerRouteFromRow(taggedOmittedRow)).toEqual({ connectionId: 'A', profile: 'work' })
    $primaryGatewayRoute.set({ connectionId: 'local', mode: 'local' })
    setConnection({ connectionId: 'A', mode: 'remote' } as never)
    render(
      <SessionViewProvider
        value={{
          ...PRIMARY_SESSION_VIEW,
          $messages,
          $runtimeId: atom<string | null>(null),
          $storedId: atom<string | null>('tg-tagged-omitted')
        }}
      >
        <ChatRuntimeBoundary
          busy={false}
          onCancel={vi.fn()}
          onEdit={vi.fn()}
          onReload={vi.fn()}
          onThreadMessagesChange={vi.fn()}
          suppressMessages={false}
        >
          <ScopeProbe />
        </ChatRuntimeBoundary>
      </SessionViewProvider>
    )
    expect(screen.getByTestId('scope').dataset.connection).toBe('A')
    expect(screen.getByTestId('scope').dataset.profile).toBe('work')

    // Changing the messaging list server from `A/work` to `A/other` with identical rows
    // still updates the mounted scope reactively via `$messagingListServerVersion`.
    await act(async () => {
      setMessagingListServer({ connectionId: 'A', profile: 'other' })
    })
    expect(screen.getByTestId('scope').dataset.connection).toBe('A')
    expect(screen.getByTestId('scope').dataset.profile).toBe('other')

    // Connectionless primary lookup MUST NOT adopt `B-only` from B's messaging list server.
    cleanup()
    $primaryGatewayRoute.set({ connectionId: null, mode: 'remote' })
    setConnection({ mode: 'remote' } as never)
    setMessagingListServer({ connectionId: 'B', profile: 'B-only' })
    $messagingSessions.set([
      makeSessionInfo({ id: 'tg-connless-isolated', profile: undefined, source: 'telegram' })
    ])
    render(
      <SessionViewProvider
        value={{
          ...PRIMARY_SESSION_VIEW,
          $messages,
          $runtimeId: atom<string | null>(null),
          $storedId: atom<string | null>('tg-connless-isolated')
        }}
      >
        <ChatRuntimeBoundary
          busy={false}
          onCancel={vi.fn()}
          onEdit={vi.fn()}
          onReload={vi.fn()}
          onThreadMessagesChange={vi.fn()}
          suppressMessages={false}
        >
          <ScopeProbe />
        </ChatRuntimeBoundary>
      </SessionViewProvider>
    )
    expect(screen.getByTestId('scope').dataset.profile).toBe('')

    cleanup()
    $primaryGatewayRoute.set({ connectionId: null, mode: 'remote' })
    setConnection({ mode: 'remote' } as never)
    setMessagingListServer({ connectionId: null, profile: 'work' })
    $messagingSessions.set([
      makeSessionInfo({ id: 'tg-mixed-omitted', profile: undefined, source: 'telegram' })
    ])
    $sessions.set([makeSessionInfo({ id: 'tg-mixed-omitted', profile: 'work' })])
    render(
      <SessionViewProvider
        value={{
          ...PRIMARY_SESSION_VIEW,
          $messages,
          $runtimeId: atom<string | null>(null),
          $storedId: atom<string | null>('tg-mixed-omitted')
        }}
      >
        <ChatRuntimeBoundary
          busy={false}
          onCancel={vi.fn()}
          onEdit={vi.fn()}
          onReload={vi.fn()}
          onThreadMessagesChange={vi.fn()}
          suppressMessages={false}
        >
          <ScopeProbe />
        </ChatRuntimeBoundary>
      </SessionViewProvider>
    )
    expect(screen.getByTestId('scope').dataset.profile).toBe('work')

    // A real listed row (`local/listed`) shadows a stale unlisted draft stub (`local/old-stub`)
    // for the same session id instead of creating artificial ambiguity.
    cleanup()
    $primaryGatewayRoute.set({ connectionId: 'local', mode: 'local' })
    setConnection({ connectionId: 'local', mode: 'local' } as never)
    $messagingSessions.set([])
    setMessagingListServer(null)
    $sessions.set([makeSessionInfo({ id: 'stub-shadowed-chat', connection_id: 'local', profile: 'listed' })])
    $unlistedSessionOwnerRows.set([
      makeSessionInfo({ id: 'stub-shadowed-chat', connection_id: 'local', profile: 'old-stub' })
    ])
    render(
      <SessionViewProvider
        value={{
          ...PRIMARY_SESSION_VIEW,
          $messages,
          $runtimeId: atom<string | null>(null),
          $storedId: atom<string | null>('stub-shadowed-chat')
        }}
      >
        <ChatRuntimeBoundary
          busy={false}
          onCancel={vi.fn()}
          onEdit={vi.fn()}
          onReload={vi.fn()}
          onThreadMessagesChange={vi.fn()}
          suppressMessages={false}
        >
          <ScopeProbe />
        </ChatRuntimeBoundary>
      </SessionViewProvider>
    )
    expect(screen.getByTestId('scope').dataset.connection).toBe('local')
    expect(screen.getByTestId('scope').dataset.profile).toBe('listed')

    // A real listed row on another gateway (`B/actual`) still shadows a stale local draft stub
    // (`local/stale`) before connection filtering, so local publishes neither owner.
    cleanup()
    $sessions.set([makeSessionInfo({ id: 'cross-gw-shadowed-stub', connection_id: 'B', profile: 'actual' })])
    $unlistedSessionOwnerRows.set([
      makeSessionInfo({ id: 'cross-gw-shadowed-stub', connection_id: 'local', profile: 'stale' })
    ])
    render(
      <SessionViewProvider
        value={{
          ...PRIMARY_SESSION_VIEW,
          $messages,
          $runtimeId: atom<string | null>(null),
          $storedId: atom<string | null>('cross-gw-shadowed-stub')
        }}
      >
        <ChatRuntimeBoundary
          busy={false}
          onCancel={vi.fn()}
          onEdit={vi.fn()}
          onReload={vi.fn()}
          onThreadMessagesChange={vi.fn()}
          suppressMessages={false}
        >
          <ScopeProbe />
        </ChatRuntimeBoundary>
      </SessionViewProvider>
    )
    expect(screen.getByTestId('scope').dataset.profile).toBe('')

    Reflect.deleteProperty(window, 'hermesDesktop')
  })

  it('does not leak a display alias or foreign connection when an aliased remote hint is on another connection or connection is unset', () => {
    $activeGatewayProfile.set('alpha')
    $activeProfile.set('alpha')
    setConnection({ connectionId: 'local', mode: 'local' } as never)
    setSessionOwnerHint('aliased-remote', {
      connectionId: 'remote-vps',
      mode: 'remote',
      profile: 'neo-alias',
      targetProfile: 'default'
    })
    $sessions.set([])

    mountBoundary(atom<string | null>('aliased-remote'))

    expect(screen.getByTestId('scope').dataset.connection).toBe('')
    expect(screen.getByTestId('scope').dataset.profile).toBe('')

    // Even when $connection is null, an absent active connection must never fall back
    // to an unscoped singleton hint from another gateway.
    act(() => setConnection(null))

    expect(screen.getByTestId('scope').dataset.connection).toBe('')
    expect(screen.getByTestId('scope').dataset.profile).toBe('')
  })

  it('prefers the reactive bound runtime owner in $sessionStates over a conflicting ambient hint and ignores mismatched bindings', () => {
    $activeGatewayProfile.set('alpha')
    $activeProfile.set('alpha')
    setConnection({ connectionId: 'local', mode: 'local' } as never)
    $fleetRoster.set({
      agents: [
        {
          connectionId: 'remote-vps',
          profile: 'neo-alias',
          profileMetadata: { display_name: 'Neo Alias', title: 'Neo' },
          targetProfile: 'default'
        }
      ]
    } as never)
    setSessionOwnerHint('shared-id', { connectionId: 'local', profile: 'alpha' })
    setSessionOwnerHint('shared-id', {
      connectionId: 'remote-vps',
      mode: 'remote',
      profile: 'neo-alias',
      targetProfile: 'default'
    })
    $sessions.set([makeSessionInfo({ connection_id: 'gateway-A', id: 'shared-id', profile: 'bot-a' })])
    $sessionStates.set({
      'rt-bound': {
        owner: { connectionId: 'remote-vps', mode: 'remote', profile: 'neo-alias', targetProfile: 'default' },
        storedSessionId: 'shared-id'
      } as never
    })

    mountBoundary(atom<string | null>('shared-id'), undefined, 'rt-bound')

    expect(screen.getByTestId('scope').dataset.connection).toBe('remote-vps')
    expect(screen.getByTestId('scope').dataset.profile).toBe('default')
    expect(screen.getByTestId('scope').dataset.displayProfile).toBe('neo-alias')
    expect(screen.getByTestId('scope').dataset.agent).toBe('Neo')

    // If the runtime entry is bound to a DIFFERENT storedSessionId, it must not be trusted.
    act(() => {
      $sessionStates.set({
        'rt-bound': {
          owner: { connectionId: 'remote-vps', mode: 'remote', profile: 'neo-alias', targetProfile: 'default' },
          storedSessionId: 'other-session'
        } as never
      })
    })

    expect(screen.getByTestId('scope').dataset.connection).toBe('local')
    expect(screen.getByTestId('scope').dataset.profile).toBe('alpha')
  })

  it('shares the resolved same-connection owner with history window reads instead of pinning ambient profile', async () => {
    const api = vi.fn().mockResolvedValue({
      messages: [],
      pagination: { has_newer: false, has_older: false, limit: 120, offset: 0, order: 'oldest', returned: 0 },
      session_id: 'stored-beta'
    })
    Object.defineProperty(window, 'hermesDesktop', { configurable: true, value: { api } })

    let revealRow!: (rowId: number, signal: AbortSignal) => Promise<null | string>

    function HistoryProbe() {
      const windowCtx = useTranscriptWindow()
      revealRow = windowCtx.revealRow!

      return null
    }

    const view = {
      ...PRIMARY_SESSION_VIEW,
      $messages,
      $runtimeId: atom<string | null>('runtime'),
      $storedId: atom<string | null>('stored-beta')
    }

    render(
      <SessionViewProvider value={view}>
        <ChatRuntimeBoundary
          busy={false}
          onCancel={vi.fn()}
          onEdit={vi.fn()}
          onReload={vi.fn()}
          onThreadMessagesChange={vi.fn()}
          suppressMessages={false}
        >
          <ScopeProbe />
          <HistoryProbe />
        </ChatRuntimeBoundary>
      </SessionViewProvider>
    )

    expect(screen.getByTestId('scope').dataset.profile).toBe('beta')

    await act(async () => {
      await revealRow(1, new AbortController().signal)
    })

    expect(api).toHaveBeenCalled()
    expect(String(api.mock.calls[0]?.[0]?.path ?? '')).toContain('profile=beta')
    expect(api.mock.calls[0]?.[0]?.connectionId).toBe('local')
    Reflect.deleteProperty(window, 'hermesDesktop')
  })

  it('reactively updates fallback owner scope when a non-ambient hint is added or removed after mount', () => {
    $activeGatewayProfile.set('alpha')
    $activeProfile.set('alpha')
    setConnection({ connectionId: 'local', mode: 'local' } as never)
    $sessions.set([])

    mountBoundary(atom<string | null>('late-hint-chat'))

    expect(screen.getByTestId('scope').dataset.connection).toBe('')
    expect(screen.getByTestId('scope').dataset.profile).toBe('')

    act(() => setSessionOwnerHint('late-hint-chat', { connectionId: 'local', profile: 'beta' }))

    expect(screen.getByTestId('scope').dataset.connection).toBe('local')
    expect(screen.getByTestId('scope').dataset.profile).toBe('beta')

    act(() => forgetSessionOwnerHintsForSession('late-hint-chat'))

    expect(screen.getByTestId('scope').dataset.connection).toBe('')
    expect(screen.getByTestId('scope').dataset.profile).toBe('')
  })

  it('does not arbitrarily pick the first row when multiple profiles on the same connection share a storedId', () => {
    $activeGatewayProfile.set('alpha')
    $activeProfile.set('alpha')
    setConnection({ connectionId: 'local', mode: 'local' } as never)
    $sessions.set([
      makeSessionInfo({ connection_id: 'local', id: 'dup-local', profile: 'beta' }),
      makeSessionInfo({ connection_id: 'local', id: 'dup-local', profile: 'gamma' })
    ])

    mountBoundary(atom<string | null>('dup-local'))

    expect(screen.getByTestId('scope').dataset.connection).toBe('')
    expect(screen.getByTestId('scope').dataset.profile).toBe('')
    expect(screen.getByTestId('scope').dataset.unresolved).toBe('true')

    act(() => setSessionOwnerHint('dup-local', { connectionId: 'local', profile: 'gamma' }))

    expect(screen.getByTestId('scope').dataset.connection).toBe('local')
    expect(screen.getByTestId('scope').dataset.profile).toBe('gamma')
    expect(screen.getByTestId('scope').dataset.unresolved).toBe('false')
  })

  it('keeps a legacy profile-only owner atomic without mixing an unrelated displayOwner connectionId', () => {
    $primaryGatewayRoute.set({ connectionId: 'gateway-A', mode: 'remote' })
    $sessions.set([makeSessionInfo({ connection_id: 'gateway-A', id: 'legacy-chat', profile: 'bot-a' })])

    function DirectScopeProbe({
      owner,
      sessionId
    }: {
      owner: { connectionId?: string; profile?: string }
      sessionId: null | string
    }) {
      const scope = useChatAgentScope(sessionId, MAIN_COMPOSER_SCOPE, owner)

      return (
        <div
          data-connection={scope.connectionId ?? ''}
          data-profile={scope.profile ?? ''}
          data-testid="direct-scope"
        />
      )
    }

    const { rerender } = render(<DirectScopeProbe owner={{ profile: 'legacy-bot' }} sessionId="legacy-chat" />)

    expect(screen.getByTestId('direct-scope').dataset.connection).toBe('')
    expect(screen.getByTestId('direct-scope').dataset.profile).toBe('legacy-bot')

    // Conversely, a connection-only owner without profile must never mix its connectionId
    // with a fallback profile from another connection.
    act(() => {
      setConnection({ connectionId: 'local', mode: 'local' } as never)
      $primaryGatewayRoute.set({ connectionId: null, mode: null })
      $sessions.set([makeSessionInfo({ connection_id: 'local', id: 'legacy-chat', profile: 'beta' })])
    })
    rerender(<DirectScopeProbe owner={{ connectionId: 'gateway-B' }} sessionId="legacy-chat" />)

    expect(screen.getByTestId('direct-scope').dataset.connection).toBe('local')
    expect(screen.getByTestId('direct-scope').dataset.profile).toBe('beta')
  })
})
