import { invoke } from "@tauri-apps/api/core";
import { isTauriEnv } from "../floating/floatingStore";
import type { HardwareIntelligenceProfile } from "../types/assistant";

export type ClientPlatformFamily = "macos" | "windows" | "linux";

export interface DesktopPlatformDescriptor {
  os: string;
  arch: string;
  session_type: string;
  desktop_environment?: string | null;
  titlebar_style: string;
  window_controls_side: "left" | "right" | string;
  transparency_supported: boolean;
  always_on_top_supported: boolean;
  shortcut_modifier: "Cmd" | "Ctrl" | string;
  tray_supported: boolean;
  wayland_limitations: string[];
}

export type GraphicsQualityTier = "high" | "balanced" | "lightweight";

let cachedDescriptor: DesktopPlatformDescriptor | null = null;

export function detectClientPlatformFamily(): ClientPlatformFamily {
  if (cachedDescriptor) {
    if (cachedDescriptor.os === "windows") return "windows";
    if (cachedDescriptor.os === "linux") return "linux";
    if (cachedDescriptor.os === "macos") return "macos";
  }
  if (typeof navigator !== "undefined") {
    const plat = `${navigator.platform || ""} ${navigator.userAgent || ""}`.toLowerCase();
    if (plat.includes("win")) return "windows";
    if (plat.includes("linux") && !plat.includes("android")) return "linux";
  }
  return "macos";
}

export function isMacOSClient(): boolean {
  return detectClientPlatformFamily() === "macos";
}

export async function fetchDesktopPlatformDescriptor(): Promise<DesktopPlatformDescriptor> {
  if (cachedDescriptor) return cachedDescriptor;
  const fam = detectClientPlatformFamily();
  const fallback: DesktopPlatformDescriptor = {
    os: fam,
    arch: "unknown",
    session_type: fam === "linux" ? "x11" : "native",
    desktop_environment: null,
    titlebar_style: fam === "macos" ? "overlay_traffic_lights" : "custom_native_controls",
    window_controls_side: fam === "macos" ? "left" : "right",
    transparency_supported: true,
    always_on_top_supported: true,
    shortcut_modifier: fam === "macos" ? "Cmd" : "Ctrl",
    tray_supported: true,
    wayland_limitations: [],
  };
  if (!isTauriEnv()) {
    cachedDescriptor = fallback;
    return cachedDescriptor;
  }
  try {
    const res = await invoke<DesktopPlatformDescriptor>("get_desktop_platform_info");
    if (res && typeof res.os === "string") {
      cachedDescriptor = res;
      return res;
    }
  } catch {
    // Fallback to browser detection
  }
  cachedDescriptor = fallback;
  return cachedDescriptor;
}

export function formatPlatformShortcut(combo: string, os?: ClientPlatformFamily): string {
  const family = os || detectClientPlatformFamily();
  if (family === "macos") {
    return combo
      .replace(/Meta\+/g, "⌘")
      .replace(/Alt\+/g, "⌥")
      .replace(/Shift\+/g, "⇧")
      .replace(/Control\+/g, "⌃")
      .replace(/Key([A-Z])/g, "$1")
      .replace("Comma", ",");
  }
  return combo
    .replace(/Meta\+/g, "Ctrl+")
    .replace(/Control\+/g, "Ctrl+")
    .replace(/Alt\+/g, "Alt+")
    .replace(/Shift\+/g, "Shift+")
    .replace(/Key([A-Z])/g, "$1")
    .replace("Comma", ",");
}

export function computeAdaptiveGraphicsTier(
  hardware?: HardwareIntelligenceProfile | null,
  webglSupported = true
): {
  tier: GraphicsQualityTier;
  maxFps: number;
  idleFps: number;
  particleDensity: number;
  resolutionScale: number;
  gpuHeavyEffects: boolean;
} {
  if (!webglSupported) {
    return {
      tier: "lightweight",
      maxFps: 30,
      idleFps: 15,
      particleDensity: 0.4,
      resolutionScale: 0.75,
      gpuHeavyEffects: false,
    };
  }
  const ramGb = hardware?.memory?.total_physical_gb ?? 16;
  const gpuType = (hardware?.gpus?.[0]?.gpu_type || "").toLowerCase();
  const hasStrongGpu = gpuType === "discrete" || gpuType === "unified";

  if (ramGb <= 8 || (!hasStrongGpu && ramGb < 12)) {
    return {
      tier: "lightweight",
      maxFps: 35,
      idleFps: 15,
      particleDensity: 0.5,
      resolutionScale: 0.85,
      gpuHeavyEffects: false,
    };
  }
  if (!hasStrongGpu && ramGb < 16) {
    return {
      tier: "balanced",
      maxFps: 50,
      idleFps: 24,
      particleDensity: 0.85,
      resolutionScale: 1.0,
      gpuHeavyEffects: true,
    };
  }
  return {
    tier: "high",
    maxFps: 60,
    idleFps: 30,
    particleDensity: 1.0,
    resolutionScale: 1.0,
    gpuHeavyEffects: true,
  };
}
