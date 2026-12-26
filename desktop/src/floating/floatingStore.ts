import { invoke } from "@tauri-apps/api/core";
import { emit, listen } from "@tauri-apps/api/event";
import { create } from "zustand";

export type OrbSizePreset = "small" | "medium" | "large" | "xlarge";
export type AppMode = "desktop" | "floating" | "background";

export const ORB_SIZE_PX: Record<OrbSizePreset, number> = {
  small: 64,
  medium: 96,
  large: 128,
  xlarge: 160,
};

export interface SavedFloatingPosition {
  x: number;
  y: number;
}

export interface FloatingPreferences {
  orbSize: OrbSizePreset;
  alwaysOnTop: boolean;
  positionLocked: boolean;
  edgeSnap: boolean;
  screenMargin: number;
  responseBubblesEnabled: boolean;
  idleOpacity: number;
  excludeFromCapture: boolean;
  savedPosition: SavedFloatingPosition | null;
}

export interface ShortcutStatusEntry {
  id: string;
  combo: string;
  description: string;
  registered: boolean;
  error?: string | null;
}

const STORAGE_KEY = "jarvis.floating.preferences.v1";

const DEFAULT_FLOATING_PREFS: FloatingPreferences = {
  orbSize: "medium",
  alwaysOnTop: true,
  positionLocked: false,
  edgeSnap: true,
  screenMargin: 16,
  responseBubblesEnabled: true,
  idleOpacity: 0.94,
  excludeFromCapture: true,
  savedPosition: null,
};

function loadFloatingPrefs(): FloatingPreferences {
  try {
    const raw = window.localStorage.getItem(STORAGE_KEY);
    if (!raw) return DEFAULT_FLOATING_PREFS;
    const parsed = JSON.parse(raw) as Partial<FloatingPreferences>;
    const size = parsed.orbSize;
    const validSize: OrbSizePreset =
      size === "small" || size === "medium" || size === "large" || size === "xlarge"
        ? size
        : "medium";
    return {
      orbSize: validSize,
      alwaysOnTop: parsed.alwaysOnTop ?? true,
      positionLocked: Boolean(parsed.positionLocked),
      edgeSnap: parsed.edgeSnap ?? true,
      screenMargin:
        typeof parsed.screenMargin === "number"
          ? Math.max(4, Math.min(48, Math.round(parsed.screenMargin)))
          : 16,
      responseBubblesEnabled: parsed.responseBubblesEnabled ?? true,
      idleOpacity:
        typeof parsed.idleOpacity === "number"
          ? Math.max(0.4, Math.min(1, parsed.idleOpacity))
          : 0.94,
      excludeFromCapture: parsed.excludeFromCapture ?? true,
      savedPosition:
        parsed.savedPosition &&
        typeof parsed.savedPosition.x === "number" &&
        typeof parsed.savedPosition.y === "number"
          ? parsed.savedPosition
          : null,
    };
  } catch {
    return DEFAULT_FLOATING_PREFS;
  }
}

function saveFloatingPrefsLocal(prefs: FloatingPreferences): void {
  try {
    window.localStorage.setItem(STORAGE_KEY, JSON.stringify(prefs));
  } catch {
    // Ignore storage error
  }
}

export function isTauriEnv(): boolean {
  return typeof window !== "undefined" && "__TAURI_INTERNALS__" in window;
}

let floatingBlurSuppressedUntil = 0;

export function suppressFloatingBlur(durationMs = 120_000): void {
  floatingBlurSuppressedUntil = Math.max(
    floatingBlurSuppressedUntil,
    Date.now() + durationMs
  );
  if (isTauriEnv()) {
    void invoke("set_floating_picker_active", { active: true }).catch(() => {});
  }
}

export function clearFloatingBlurSuppression(): void {
  floatingBlurSuppressedUntil = 0;
  if (isTauriEnv()) {
    void invoke("set_floating_picker_active", { active: false }).catch(() => {});
  }
}

export function isFloatingBlurSuppressed(): boolean {
  return Date.now() < floatingBlurSuppressedUntil;
}

export async function switchAppMode(
  mode: AppMode,
  navAction?: string
): Promise<AppMode> {
  useFloatingStore.getState().setAppMode(mode);
  if (isTauriEnv()) {
    try {
      const res = await invoke<string>("switch_app_mode", {
        mode,
        navAction: navAction ?? null,
      });
      if (res === "desktop" || res === "floating" || res === "background") {
        useFloatingStore.getState().setAppMode(res);
        return res;
      }
    } catch {
      // ignore if outside Tauri
    }
  }
  return mode;
}

interface FloatingStoreState {
  appMode: AppMode;
  prefs: FloatingPreferences;
  shortcutStatus: ShortcutStatusEntry[];
  setAppMode: (mode: AppMode) => void;
  updatePrefs: (patch: Partial<FloatingPreferences>, broadcast?: boolean) => void;
  setShortcutStatus: (items: ShortcutStatusEntry[]) => void;
}

export const useFloatingStore = create<FloatingStoreState>((set, get) => ({
  appMode: "desktop",
  prefs: loadFloatingPrefs(),
  shortcutStatus: [],
  setAppMode: (appMode) => set({ appMode }),
  updatePrefs: (patch, broadcast = true) => {
    const next: FloatingPreferences = {
      ...get().prefs,
      ...patch,
    };
    saveFloatingPrefsLocal(next);
    set({ prefs: next });
    if (broadcast && isTauriEnv()) {
      void emit("floating-settings-sync", next).catch(() => {});
      if (patch.excludeFromCapture !== undefined) {
        void invoke("set_floating_capture_excluded", {
          excluded: next.excludeFromCapture,
        }).catch(() => {});
      }
      if (patch.alwaysOnTop !== undefined) {
        void invoke("set_floating_always_on_top", {
          alwaysOnTop: next.alwaysOnTop,
        }).catch(() => {});
      }
    }
  },
  setShortcutStatus: (shortcutStatus) => set({ shortcutStatus }),
}));

let syncInitialized = false;

export function initFloatingStoreSync(): void {
  if (syncInitialized) return;
  syncInitialized = true;

  if (typeof window !== "undefined") {
    window.addEventListener("storage", (ev) => {
      if (ev.key === STORAGE_KEY && ev.newValue) {
        try {
          const parsed = JSON.parse(ev.newValue) as FloatingPreferences;
          useFloatingStore.getState().updatePrefs(parsed, false);
        } catch {
          // ignore
        }
      }
    });
  }

  if (isTauriEnv()) {
    const initialPrefs = useFloatingStore.getState().prefs;
    void invoke("set_floating_capture_excluded", {
      excluded: initialPrefs.excludeFromCapture,
    }).catch(() => {});
    void invoke("set_floating_always_on_top", {
      alwaysOnTop: initialPrefs.alwaysOnTop,
    }).catch(() => {});
    void listen<FloatingPreferences>("floating-settings-sync", (ev) => {
      if (ev.payload) {
        saveFloatingPrefsLocal(ev.payload);
        useFloatingStore.setState({ prefs: ev.payload });
      }
    });
    void listen<string>("app-mode-changed", (ev) => {
      const m = ev.payload;
      if (m === "desktop" || m === "floating" || m === "background") {
        useFloatingStore.getState().setAppMode(m);
      }
    });
    void invoke<string>("get_app_mode")
      .then((m) => {
        if (m === "desktop" || m === "floating" || m === "background") {
          useFloatingStore.getState().setAppMode(m);
        }
      })
      .catch(() => {});
    void invoke<ShortcutStatusEntry[]>("get_shortcut_status")
      .then((list) => {
        if (Array.isArray(list)) {
          useFloatingStore.getState().setShortcutStatus(list);
        }
      })
      .catch(() => {});
  }
}
