import { beforeEach, describe, expect, it } from 'vitest'

import { $rosterHydrated, $selectedRosterHydrated, $selectedRosterKey } from './bot-state'
import { reconcileRosterSelection } from './roster-pane'
import type { GatewaySource, RosterRow } from './types'

describe('reconcileRosterSelection with non-authoritative source snapshots', () => {
  beforeEach(() => {
    $rosterHydrated.set(true)
    $selectedRosterHydrated.set(true)
    $selectedRosterKey.set('')
  })

  it('preserves a persisted peer selection when sourcesAuthoritative is false and remembered sources are local-only', () => {
    $selectedRosterKey.set('peer::lab')
    const localRow: RosterRow = { connectionId: 'local', name: 'default', sourceScoped: true }
    const rememberedLocalOnly: GatewaySource[] = [{ connectionId: 'local', kind: 'local', reachable: true }]

    reconcileRosterSelection([localRow], rememberedLocalOnly, {}, false)

    expect($selectedRosterKey.get()).toBe('peer::lab')
  })

  it('does not let remembered reachable sources override a fresh non-authoritative row marked unreachable', () => {
    const unavailablePeer: RosterRow = {
      connectionId: 'peer',
      name: 'lab',
      remoteSource: true,
      sourceMissing: false,
      sourceReachable: false,
      sourceScoped: true
    }
    const availableLocal: RosterRow = {
      connectionId: 'local',
      name: 'default',
      sourceMissing: false,
      sourceReachable: true,
      sourceScoped: true
    }
    const staleRememberedSources: GatewaySource[] = [
      { connectionId: 'peer', kind: 'remote', reachable: true },
      { connectionId: 'local', kind: 'local', reachable: true }
    ]

    reconcileRosterSelection([unavailablePeer, availableLocal], staleRememberedSources, {}, false)

    expect($selectedRosterKey.get()).toBe('local::default')
  })
})
