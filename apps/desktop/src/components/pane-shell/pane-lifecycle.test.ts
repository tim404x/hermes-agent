import { describe, expect, it } from 'vitest'

import { DEFAULT_HOT_HIDDEN_PANE_CAP, emptyPaneLifecycleState, reconcilePaneLifecycle } from './pane-lifecycle'

const visit = (state: ReturnType<typeof emptyPaneLifecycleState>, activeId: string, paneIds: string[]) =>
  reconcilePaneLifecycle(state, { activeId, paneIds })

describe('per-zone pane lifecycle', () => {
  it('keeps up to 6 recent hidden panes warm by default and parks older panes', () => {
    expect(DEFAULT_HOT_HIDDEN_PANE_CAP).toBe(6)

    const paneIds = ['a', 'b', 'c', 'd', 'e', 'f', 'g', 'h']
    let state = emptyPaneLifecycleState()

    for (const active of paneIds) {
      state = visit(state, active, paneIds)
    }

    expect(state.entries).toMatchObject({
      a: { lifecycle: 'parked' },
      b: { lifecycle: 'hot-hidden' },
      c: { lifecycle: 'hot-hidden' },
      d: { lifecycle: 'hot-hidden' },
      e: { lifecycle: 'hot-hidden' },
      f: { lifecycle: 'hot-hidden' },
      g: { lifecycle: 'hot-hidden' },
      h: { lifecycle: 'visible' }
    })
  })

  it('respects an explicit smaller hotHiddenCap', () => {
    let state = emptyPaneLifecycleState()
    const paneIds = ['a', 'b', 'c', 'd']

    for (const active of paneIds) {
      state = reconcilePaneLifecycle(state, { activeId: active, hotHiddenCap: 2, paneIds })
    }

    expect(state.entries).toMatchObject({
      a: { lifecycle: 'parked' },
      b: { lifecycle: 'hot-hidden' },
      c: { lifecycle: 'hot-hidden' },
      d: { lifecycle: 'visible' }
    })
  })

  it('tracks recency independently for each zone state', () => {
    const zoneA = visit(visit(emptyPaneLifecycleState(), 'a', ['a', 'b']), 'b', ['a', 'b'])
    const zoneB = visit(emptyPaneLifecycleState(), 'x', ['x', 'y'])

    expect(zoneA.entries.a.lifecycle).toBe('hot-hidden')
    expect(zoneA.entries.b.lifecycle).toBe('visible')
    expect(zoneB.entries.x.lifecycle).toBe('visible')
    expect(zoneB.entries.y).toBeUndefined()
  })

  it('keeps a hidden terminal alive outside the normal cap', () => {
    let state = emptyPaneLifecycleState()
    const paneIds = ['terminal', 'a', 'b', 'c']

    const reconcile = (activeId: string) => {
      state = reconcilePaneLifecycle(state, {
        activeId,
        hotHiddenCap: 1,
        keepAlive: id => id === 'terminal',
        paneIds
      })
    }

    reconcile('terminal')
    reconcile('a')
    reconcile('b')
    reconcile('c')

    expect(state.entries.terminal.lifecycle).toBe('hot-hidden')
    expect(state.entries.b.lifecycle).toBe('hot-hidden')
    expect(state.entries.a.lifecycle).toBe('parked')
  })

  it('forgets panes that leave a zone and remounts a parked pane when selected', () => {
    const paneIds = ['a', 'b', 'c', 'd', 'e', 'f', 'g', 'h']
    let state = visit(emptyPaneLifecycleState(), 'a', paneIds)

    for (const active of paneIds.slice(1)) {
      state = visit(state, active, paneIds)
    }

    expect(state.entries.a.lifecycle).toBe('parked')

    state = visit(state, 'a', paneIds.slice(0, -1))

    expect(state.entries.a.lifecycle).toBe('visible')
    expect(state.entries.h).toBeUndefined()
  })
})
