import type { AudioMetrics } from '../../types/assistant'
export type Personality = 'jarvis' | 'friday'
export type OrbState =
  | 'ready'
  | 'listening'
  | 'thinking'
  | 'speaking'
  | 'executing'
  | 'planning'
  | 'researching'
  | 'analyzing'
  | 'generating'
  | 'recovering'
  | 'verifying'
  | 'cancelling'
  | 'cancelled'
  | 'complete'
  | 'muted'
  | 'error'
  | 'offline'
  | 'approval'

export interface OrbVisualColors {
  jarvisPrimary?: [number, number, number]
  jarvisSecondary?: [number, number, number]
  jarvisHighlight?: [number, number, number]
  fridayPrimary?: [number, number, number]
  fridaySecondary?: [number, number, number]
  fridayHighlight?: [number, number, number]
  particleRgb?: [number, number, number]
  glowRgb?: [number, number, number]
  brightness?: number
  saturation?: number
  glowIntensity?: number
  auraIntensity?: number
  transparency?: number
  colorBlend?: number
  edgeIllumination?: number
  internalLuminosity?: number
}

export interface StarlightVisualConfig {
  bgColor?: string
  isLightTheme?: boolean
  starDensity?: number
  starBrightness?: number
  starSize?: number
  twinkleIntensity?: number
  movementSpeed?: number
  particleDensity?: number
  ambientGlow?: number
  cursorInteraction?: boolean
  parallaxIntensity?: number
}

export interface OrbAnimationVisualConfig {
  sizeScale?: number
  idleBreathing?: number
  deformation?: number
  energySpeed?: number
  floatingMovement?: number
  audioSensitivity?: number
  speakingIntensity?: number
  listeningIntensity?: number
  executingIntensity?: number
  particleQuantity?: number
  transitionSpeed?: number
  openingAnimation?: boolean
  maxFps?: number
  idleFps?: number
  resScale?: number
  gpuHeavyEffects?: boolean
}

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
  /** Transparent desktop overlay mode: omits opaque backdrop & full-screen starfield. */
  transparent?: boolean
  /** Phase 9.9 custom orb shader colours, starlight & animation scalars */
  orbColors?: OrbVisualColors
  starlight?: StarlightVisualConfig
  animConfig?: OrbAnimationVisualConfig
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
