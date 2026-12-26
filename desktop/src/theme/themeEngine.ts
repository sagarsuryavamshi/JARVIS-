export type ThemeId = "midnight_black" | "warm_ivory" | "soft_grey" | "winter_charcoal" | "system";
export type ResolvedThemeId = "midnight_black" | "warm_ivory" | "soft_grey" | "winter_charcoal";

export function isLightThemeId(id: ResolvedThemeId): boolean {
  return THEME_PALETTES[id]?.isLight ?? false;
}

export interface ThemePalette {
  id: ResolvedThemeId;
  label: string;
  isLight: boolean;
  bgMain: string;
  bgSecondary: string;
  surface: string;
  border: string;
  textPrimary: string;
  textSecondary: string;
  starfieldBg: string;
}

export const THEME_PALETTES: Record<ResolvedThemeId, ThemePalette> = {
  midnight_black: {
    id: "midnight_black",
    label: "Midnight Black",
    isLight: false,
    bgMain: "#03050a",
    bgSecondary: "#090c14",
    surface: "#0d111a",
    border: "rgba(255, 255, 255, 0.10)",
    textPrimary: "#ffffff",
    textSecondary: "#a3a3a3",
    starfieldBg: "#03050a",
  },
  warm_ivory: {
    id: "warm_ivory",
    label: "Warm Ivory",
    isLight: true,
    bgMain: "#F7F5EF",
    bgSecondary: "#F0EDE5",
    surface: "#FFFDF8",
    border: "#DDD9CF",
    textPrimary: "#24231F",
    textSecondary: "#66635C",
    starfieldBg: "#F7F5EF",
  },
  soft_grey: {
    id: "soft_grey",
    label: "Soft Grey",
    isLight: true,
    bgMain: "#EDEFF2",
    bgSecondary: "#E3E6EB",
    surface: "#F8F9FB",
    border: "#D6D9DE",
    textPrimary: "#202124",
    textSecondary: "#60656D",
    starfieldBg: "#EDEFF2",
  },
  winter_charcoal: {
    id: "winter_charcoal",
    label: "Winter Charcoal",
    isLight: false,
    bgMain: "#191919",
    bgSecondary: "#222221",
    surface: "#303030",
    border: "rgba(255, 255, 255, 0.10)",
    textPrimary: "#ECECEC",
    textSecondary: "#9E9E9E",
    starfieldBg: "#191919",
  },
};

export function resolveThemeId(pref: ThemeId): ResolvedThemeId {
  if (pref !== "system") return pref;
  if (typeof window !== "undefined" && window.matchMedia) {
    return window.matchMedia("(prefers-color-scheme: dark)").matches
      ? "midnight_black"
      : "warm_ivory";
  }
  return "midnight_black";
}

export function applyThemeToDocument(pref: ThemeId): ResolvedThemeId {
  const resolved = resolveThemeId(pref);
  if (typeof document === "undefined") return resolved;
  const pal = THEME_PALETTES[resolved];
  const root = document.documentElement;
  root.dataset.theme = resolved;
  root.classList.toggle("dark", !pal.isLight);
  root.style.colorScheme = pal.isLight ? "light" : "dark";
  root.style.setProperty("--j-bg", pal.bgMain);
  root.style.setProperty("--j-bg-secondary", pal.bgSecondary);
  root.style.setProperty("--j-surface", pal.surface);
  root.style.setProperty("--j-border", pal.border);
  root.style.setProperty("--j-text", pal.textPrimary);
  root.style.setProperty("--j-text-muted", pal.textSecondary);
  return resolved;
}
