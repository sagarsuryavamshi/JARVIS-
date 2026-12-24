import type { AudioMetrics } from '../../types/assistant'
export type Personality = 'jarvis' | 'friday'
export type OrbState = 'ready' | 'listening' | 'thinking' | 'speaking' | 'executing' | 'complete' | 'muted' | 'error' | 'offline' | 'approval'
export interface VisualOptions {
  personality?: Personality
  state?: OrbState
  /** Smoothly dock and scale the orb into upper header position for expanded chat mode. */
  docked?: boolean
  /** Keep task orbit active even while speaking/listening. */
  executing?: boolean
  /** 0 through 1, or null for indeterminate. */
  progress?: number | null
  reduced?: boolean
  stars?: boolean
  visible?: boolean
}
export interface OrbController {
  update(options: VisualOptions): void
  /** Live normalized microphone, playback, and spectral audio metrics. Call at 20–40 Hz. */
  audio(input: number, output: number, brightness?: number, metrics?: AudioMetrics): void
  replay(): void
  pulse(): void
  resize(): void
  readonly renderer: 'WebGL 2' | 'Canvas 2D'
  dispose(): void
}
export function createOrb(host: HTMLElement,options?: VisualOptions & {anchor?: HTMLElement}): OrbController
