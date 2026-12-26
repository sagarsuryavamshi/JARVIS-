import type {
  OrbAnimationVisualConfig,
  OrbVisualColors,
  StarlightVisualConfig,
} from "../graphics/sky/orb";
import type { FullAppSettings } from "../types/assistant";
import { hexToRgbNorm, hexToRgbTuple } from "./orbPresets";
import { THEME_PALETTES, type ResolvedThemeId } from "./themeEngine";

export function buildSkyPropsFromSettings(
  cfg: FullAppSettings | null,
  resolvedTheme: ResolvedThemeId,
  personalityId: string
): {
  starsEnabled: boolean;
  orbColors?: OrbVisualColors;
  starlight?: StarlightVisualConfig;
  animConfig?: OrbAnimationVisualConfig;
} {
  const pal = THEME_PALETTES[resolvedTheme];
  if (!cfg) {
    return {
      starsEnabled: true,
      starlight: {
        bgColor: pal.starfieldBg,
        isLightTheme: pal.isLight,
      },
    };
  }

  const j = cfg.orb.jarvis;
  const f = cfg.orb.friday;
  const isFriday = personalityId.toLowerCase() === "friday";
  const activeCol = isFriday ? f : j;

  const orbColors: OrbVisualColors = {
    jarvisPrimary: hexToRgbNorm(j.primary),
    jarvisSecondary: hexToRgbNorm(j.secondary),
    jarvisHighlight: hexToRgbNorm(j.highlight),
    fridayPrimary: hexToRgbNorm(f.primary),
    fridaySecondary: hexToRgbNorm(f.secondary),
    fridayHighlight: hexToRgbNorm(f.highlight),
    particleRgb: hexToRgbTuple(activeCol.particle),
    glowRgb: hexToRgbTuple(activeCol.glow),
    brightness: activeCol.brightness,
    saturation: activeCol.saturation,
    glowIntensity: activeCol.glow_intensity,
    auraIntensity: activeCol.aura_intensity ?? 1.0,
    transparency: activeCol.transparency,
    colorBlend: activeCol.color_blend,
    edgeIllumination: activeCol.edge_illumination,
    internalLuminosity: activeCol.internal_luminosity,
  };

  const isWinter = resolvedTheme === "winter_charcoal";
  const starTheme = pal.isLight ? cfg.appearance.light_starlight : cfg.appearance.dark_starlight;
  const starlight: StarlightVisualConfig = {
    bgColor: pal.starfieldBg,
    isLightTheme: pal.isLight,
    starDensity: isWinter ? starTheme.star_density * 0.25 : starTheme.star_density,
    starBrightness: isWinter ? starTheme.star_brightness * 0.4 : starTheme.star_brightness,
    starSize: isWinter ? starTheme.star_size * 0.65 : starTheme.star_size,
    twinkleIntensity: starTheme.twinkle_intensity,
    movementSpeed: starTheme.movement_speed,
    particleDensity:
      (isWinter ? 0.35 : 1.0) * starTheme.particle_density * cfg.performance.particle_density,
    ambientGlow: starTheme.ambient_glow,
    cursorInteraction: starTheme.cursor_interaction,
    parallaxIntensity: starTheme.parallax_intensity,
  };

  const a = cfg.orb.animation;
  const p = cfg.performance;
  const animConfig: OrbAnimationVisualConfig = {
    sizeScale: a.orb_size,
    idleBreathing: a.idle_breathing,
    deformation: a.deformation_strength,
    energySpeed: a.energy_speed,
    floatingMovement: a.floating_movement,
    audioSensitivity: a.audio_sensitivity,
    speakingIntensity: a.speaking_intensity,
    listeningIntensity: a.listening_intensity,
    executingIntensity: a.executing_intensity,
    particleQuantity: a.particle_quantity * p.particle_density,
    transitionSpeed: a.transition_speed,
    openingAnimation: cfg.general.opening_animation,
    maxFps: p.max_fps,
    idleFps: p.idle_fps,
    resScale: p.resolution_scale,
    gpuHeavyEffects: p.gpu_heavy_effects,
  };

  return {
    starsEnabled: starTheme.enabled && starTheme.preset !== "off",
    orbColors,
    starlight,
    animConfig,
  };
}
