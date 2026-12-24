export type QualityPresetName = "high" | "balanced" | "low_power";
export type MaterialVariation = "liquid_glass" | "pearlescent" | "liquid_energy";
export type ShaderImplementation = "physical" | "transmission" | "custom_glsl";
export type LightingEnvironmentMode = "studio_hdri" | "studio_lights";

export interface QualityPreset {
  name: QualityPresetName;
  label: string;
  lod: "high" | "medium" | "low";
  dpr: [number, number];
  antialias: boolean;
  transmissionSamples: number;
  transmissionResolution: number;
  enablePostProcessing: boolean;
  envIntensityMultiplier: number;
  animate: boolean;
}

export const QUALITY_PRESETS: Record<QualityPresetName, QualityPreset> = {
  high: {
    name: "high",
    label: "High Quality",
    lod: "high",
    dpr: [1, 2],
    antialias: true,
    transmissionSamples: 8,
    transmissionResolution: 512,
    enablePostProcessing: true,
    envIntensityMultiplier: 1.0,
    animate: true,
  },
  balanced: {
    name: "balanced",
    label: "Balanced",
    lod: "medium",
    dpr: [1, 1.5],
    antialias: true,
    transmissionSamples: 4,
    transmissionResolution: 256,
    enablePostProcessing: false,
    envIntensityMultiplier: 0.9,
    animate: true,
  },
  low_power: {
    name: "low_power",
    label: "Low Power",
    lod: "low",
    dpr: [1, 1],
    antialias: false,
    transmissionSamples: 2,
    transmissionResolution: 128,
    enablePostProcessing: false,
    envIntensityMultiplier: 0.75,
    animate: false,
  },
};

export interface PersonalityPalette {
  id: "jarvis" | "friday";
  primary: string;
  deep: string;
  highlight: string;
  white: string;
}

export const PERSONALITY_PALETTES: Record<"jarvis" | "friday", PersonalityPalette> = {
  jarvis: {
    id: "jarvis",
    primary: "#2563EB",
    deep: "#061A40",
    highlight: "#7DD3FC",
    white: "#E0F2FE",
  },
  friday: {
    id: "friday",
    primary: "#F472B6",
    deep: "#3B0764",
    highlight: "#C084FC",
    white: "#FFF1F2",
  },
};

export interface GraphicsTunables {
  materialVariation: MaterialVariation;
  shaderImpl: ShaderImplementation;
  lightingMode: LightingEnvironmentMode;
  qualityPreset: QualityPresetName;
  transmission: number;
  ior: number;
  thickness: number;
  roughness: number;
  reflectivity: number;
  iridescence: number;
  fresnelPower: number;
  noiseScale: number;
  envIntensity: number;
  subtleBloom: boolean;
  stationaryMode: boolean;
}

export const DEFAULT_GRAPHICS_TUNABLES: GraphicsTunables = {
  materialVariation: "liquid_glass",
  shaderImpl: "physical",
  lightingMode: "studio_hdri",
  qualityPreset: "balanced",
  transmission: 0.92,
  ior: 1.48,
  thickness: 0.95,
  roughness: 0.06,
  reflectivity: 0.75,
  iridescence: 0.65,
  fresnelPower: 2.6,
  noiseScale: 2.4,
  envIntensity: 1.15,
  subtleBloom: false,
  stationaryMode: false,
};
