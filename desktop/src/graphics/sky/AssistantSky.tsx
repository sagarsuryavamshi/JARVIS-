import { useLayoutEffect, useRef } from 'react'
import type { RefObject } from 'react'
import type { AudioMetrics } from '../../types/assistant'
import { createOrb } from './orb.js'
import type {
  OrbAnimationVisualConfig,
  OrbController,
  OrbState,
  OrbVisualColors,
  Personality,
  StarlightVisualConfig,
} from './orb.js'

export type MeterCallback = (
  mic: number,
  playback: number,
  brightness?: number,
  metrics?: AudioMetrics
) => void
export interface AssistantSkyProps {
  /** The blank region reserved for the orb. Keep it mounted during conversation changes. */
  anchor: RefObject<HTMLElement | null>
  personality: Personality
  state: OrbState
  docked?: boolean
  executing?: boolean
  progress?: number | null
  visible?: boolean
  stars?: boolean
  transparent?: boolean
  /** Omit for the system preference. */
  reduced?: boolean
  orbColors?: OrbVisualColors
  starlight?: StarlightVisualConfig
  animConfig?: OrbAnimationVisualConfig
  /** Stable adapter to an existing audio meter. Must return its unsubscribe function. */
  subscribeLevels?: (update: MeterCallback) => () => void
  /** Increment only to explicitly replay the launch. */
  replayKey?: number
  /** Increment to trigger an instantaneous arrival pulse without resetting opacity to 0. */
  pulseKey?: number
  /** Increment when the anchor moves without resizing. */
  layoutKey?: number
}

/** Mount once as the lowest layer in a positioned, isolated container.
 * Render the interactive UI above it and leave the stage transparent. */
export function AssistantSky(props: AssistantSkyProps) {
  const {
    anchor, personality, state, docked = false, executing = false, progress = null, visible = true, stars = true,
    transparent = false, reduced, orbColors, starlight, animConfig, subscribeLevels, replayKey = 0, pulseKey = 0, layoutKey = 0
  } = props
  const host = useRef<HTMLDivElement>(null)
  const view = useRef<OrbController | null>(null)
  const replay = useRef(replayKey)
  const pulse = useRef(pulseKey)
  const initial = useRef({
    personality,
    state,
    docked,
    executing,
    progress,
    visible,
    stars,
    transparent,
    reduced,
    orbColors,
    starlight,
    animConfig,
  })
  useLayoutEffect(() => {
    if (!host.current) return
    const orb = createOrb(host.current, { ...initial.current, anchor: anchor.current ?? undefined })
    view.current = orb
    return () => { view.current = null; orb.dispose() }
  }, [anchor])
  useLayoutEffect(() => {
    view.current?.update({
      personality,
      state,
      docked,
      executing,
      progress,
      visible,
      stars,
      transparent,
      reduced,
      orbColors,
      starlight,
      animConfig,
    })
  }, [anchor, personality, state, docked, executing, progress, visible, stars, transparent, reduced, orbColors, starlight, animConfig])
  useLayoutEffect(() => {
    if (!subscribeLevels || !visible || (state !== 'listening' && state !== 'speaking')) {
      view.current?.audio(0, 0, 0)
      return
    }
    let mounted = true
    const unsubscribe = subscribeLevels((mic, output, brightness, metrics) => {
      if (mounted) view.current?.audio(mic, output, brightness, metrics)
    })
    return () => {
      mounted = false
      unsubscribe()
      view.current?.audio(0, 0, 0)
    }
  }, [subscribeLevels, visible, state])
  useLayoutEffect(() => {
    if (replay.current !== replayKey) { replay.current = replayKey; view.current?.replay() }
  }, [replayKey])
  useLayoutEffect(() => {
    if (pulse.current !== pulseKey) { pulse.current = pulseKey; view.current?.pulse() }
  }, [pulseKey])
  useLayoutEffect(() => { view.current?.resize() }, [layoutKey])
  return <div aria-hidden="true" ref={host}
    style={{ position: 'absolute', inset: 0, pointerEvents: 'none', overflow: 'hidden', zIndex: 0 }} />
}
