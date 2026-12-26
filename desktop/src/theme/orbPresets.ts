export interface OrbColorSpec {
  preset: string;
  primary: string;
  secondary: string;
  highlight: string;
  energy: string;
  glow: string;
  particle: string;
  brightness: number;
  saturation: number;
  glow_intensity: number;
  transparency: number;
  color_blend: number;
  edge_illumination: number;
  internal_luminosity: number;
}

export interface OrbPresetDefinition {
  id: string;
  name: string;
  colors: OrbColorSpec;
}

const DEFAULT_SCALARS = {
  brightness: 1.0,
  saturation: 1.0,
  glow_intensity: 1.0,
  transparency: 1.0,
  color_blend: 0.5,
  edge_illumination: 1.0,
  internal_luminosity: 1.0,
};

export const ORB_COLOR_PRESETS: OrbPresetDefinition[] = [
  {
    id: "arctic_blue",
    name: "Arctic Blue",
    colors: {
      preset: "arctic_blue",
      primary: "#071FFF",
      secondary: "#06A4FF",
      highlight: "#91E0FF",
      energy: "#218CFF",
      glow: "#38BDF8",
      particle: "#6FC9FF",
      ...DEFAULT_SCALARS,
    },
  },
  {
    id: "electric_cyan",
    name: "Electric Cyan",
    colors: {
      preset: "electric_cyan",
      primary: "#0088CC",
      secondary: "#00E5FF",
      highlight: "#C2FBFF",
      energy: "#18FFFF",
      glow: "#22D3EE",
      particle: "#67E8F9",
      ...DEFAULT_SCALARS,
    },
  },
  {
    id: "rose_pink",
    name: "Rose Pink",
    colors: {
      preset: "rose_pink",
      primary: "#E80B75",
      secondary: "#FF4F85",
      highlight: "#FFE0FF",
      energy: "#FF6EB5",
      glow: "#F472B6",
      particle: "#FF9BD4",
      ...DEFAULT_SCALARS,
    },
  },
  {
    id: "emerald_green",
    name: "Emerald Green",
    colors: {
      preset: "emerald_green",
      primary: "#047857",
      secondary: "#10B981",
      highlight: "#A7F3D0",
      energy: "#34D399",
      glow: "#10B981",
      particle: "#6EE7B7",
      ...DEFAULT_SCALARS,
    },
  },
  {
    id: "liquid_gold",
    name: "Liquid Gold",
    colors: {
      preset: "liquid_gold",
      primary: "#B45309",
      secondary: "#F59E0B",
      highlight: "#FEF3C7",
      energy: "#FBBF24",
      glow: "#F59E0B",
      particle: "#FDE68A",
      ...DEFAULT_SCALARS,
    },
  },
  {
    id: "sunset_orange",
    name: "Sunset Orange",
    colors: {
      preset: "sunset_orange",
      primary: "#C2410C",
      secondary: "#FB7185",
      highlight: "#FFEDD5",
      energy: "#F97316",
      glow: "#FB923C",
      particle: "#FDBA74",
      ...DEFAULT_SCALARS,
    },
  },
  {
    id: "crimson_red",
    name: "Crimson Red",
    colors: {
      preset: "crimson_red",
      primary: "#991B1B",
      secondary: "#EF4444",
      highlight: "#FECACA",
      energy: "#F87171",
      glow: "#EF4444",
      particle: "#FCA5A5",
      ...DEFAULT_SCALARS,
    },
  },
  {
    id: "royal_purple",
    name: "Royal Purple",
    colors: {
      preset: "royal_purple",
      primary: "#5B21B6",
      secondary: "#A855F7",
      highlight: "#EDE9FE",
      energy: "#C084FC",
      glow: "#A855F7",
      particle: "#D8B4FE",
      ...DEFAULT_SCALARS,
    },
  },
  {
    id: "pearl_white",
    name: "Pearl White",
    colors: {
      preset: "pearl_white",
      primary: "#64748B",
      secondary: "#CBD5E1",
      highlight: "#FFFFFF",
      energy: "#E2E8F0",
      glow: "#F1F5F9",
      particle: "#FFFFFF",
      ...DEFAULT_SCALARS,
      saturation: 0.35,
    },
  },
  {
    id: "midnight_violet",
    name: "Midnight Violet",
    colors: {
      preset: "midnight_violet",
      primary: "#311068",
      secondary: "#7C3AED",
      highlight: "#DDD6FE",
      energy: "#8B5CF6",
      glow: "#A78BFA",
      particle: "#C4B5FD",
      ...DEFAULT_SCALARS,
    },
  },
  {
    id: "ocean_teal",
    name: "Ocean Teal",
    colors: {
      preset: "ocean_teal",
      primary: "#0F766E",
      secondary: "#14B8A6",
      highlight: "#CCFBF1",
      energy: "#2DD4BF",
      glow: "#14B8A6",
      particle: "#5EEAD4",
      ...DEFAULT_SCALARS,
    },
  },
  {
    id: "silver_mercury",
    name: "Silver Mercury",
    colors: {
      preset: "silver_mercury",
      primary: "#475569",
      secondary: "#94A3B8",
      highlight: "#F8FAFC",
      energy: "#CBD5E1",
      glow: "#94A3B8",
      particle: "#E2E8F0",
      ...DEFAULT_SCALARS,
      saturation: 0.25,
    },
  },
  {
    id: "aurora_multicolour",
    name: "Aurora Multicolour",
    colors: {
      preset: "aurora_multicolour",
      primary: "#0EA5E9",
      secondary: "#A855F7",
      highlight: "#A7F3D0",
      energy: "#22D3EE",
      glow: "#C084FC",
      particle: "#5EEAD4",
      ...DEFAULT_SCALARS,
      saturation: 1.15,
    },
  },
];

export function hexToRgbNorm(hex: string): [number, number, number] {
  const clean = hex.replace("#", "").trim();
  if (!/^[0-9a-fA-F]{6}$/.test(clean)) return [0.22, 0.74, 0.97];
  return [
    parseInt(clean.slice(0, 2), 16) / 255,
    parseInt(clean.slice(2, 4), 16) / 255,
    parseInt(clean.slice(4, 6), 16) / 255,
  ];
}

export function hexToRgbTuple(hex: string): [number, number, number] {
  const clean = hex.replace("#", "").trim();
  if (!/^[0-9a-fA-F]{6}$/.test(clean)) return [56, 189, 248];
  return [
    parseInt(clean.slice(0, 2), 16),
    parseInt(clean.slice(2, 4), 16),
    parseInt(clean.slice(4, 6), 16),
  ];
}

function hslToHex(h: number, s: number, l: number): string {
  const hh = ((h % 360) + 360) % 360;
  const ss = Math.max(0, Math.min(1, s));
  const ll = Math.max(0, Math.min(1, l));
  const c = (1 - Math.abs(2 * ll - 1)) * ss;
  const x = c * (1 - Math.abs(((hh / 60) % 2) - 1));
  const m = ll - c / 2;
  let r = 0;
  let g = 0;
  let b = 0;
  if (hh < 60) [r, g, b] = [c, x, 0];
  else if (hh < 120) [r, g, b] = [x, c, 0];
  else if (hh < 180) [r, g, b] = [0, c, x];
  else if (hh < 240) [r, g, b] = [0, x, c];
  else if (hh < 300) [r, g, b] = [x, 0, c];
  else [r, g, b] = [c, 0, x];
  const toHex = (n: number) =>
    Math.round((n + m) * 255)
      .toString(16)
      .padStart(2, "0");
  return `#${toHex(r)}${toHex(g)}${toHex(b)}`;
}

export function hexToHsl(hex: string): [number, number, number] {
  const [r, g, b] = hexToRgbNorm(hex);
  const max = Math.max(r, g, b);
  const min = Math.min(r, g, b);
  const l = (max + min) / 2;
  if (max === min) return [0, 0, l];
  const d = max - min;
  const s = l > 0.5 ? d / (2 - max - min) : d / (max + min);
  let h = 0;
  if (max === r) h = (g - b) / d + (g < b ? 6 : 0);
  else if (max === g) h = (b - r) / d + 2;
  else h = (r - g) / d + 4;
  return [h * 60, s, l];
}

/** Generate harmonious secondary, highlight, energy, glow, and particle colours from a primary HEX. */
export function deriveHarmonyFromPrimary(
  primaryHex: string,
  prev?: OrbColorSpec
): OrbColorSpec {
  const [h, s, l] = hexToHsl(primaryHex);
  return {
    ...(prev || DEFAULT_SCALARS),
    preset: "custom",
    primary: primaryHex,
    secondary: hslToHex(h + 26, Math.min(1, s * 0.95 + 0.05), Math.min(0.68, l + 0.14)),
    highlight: hslToHex(h + 14, Math.min(1, s * 0.7 + 0.1), Math.min(0.92, l + 0.34)),
    energy: hslToHex(h + 12, Math.min(1, s), Math.min(0.66, l + 0.1)),
    glow: hslToHex(h + 18, Math.min(1, s * 0.9), Math.min(0.7, l + 0.14)),
    particle: hslToHex(h + 22, Math.min(1, s * 0.85), Math.min(0.84, l + 0.24)),
  };
}
