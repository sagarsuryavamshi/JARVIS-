import { invoke } from "@tauri-apps/api/core";
import { useEffect, useMemo, useRef, useState } from "react";
import {
  Activity,
  AppWindow,
  Brain,
  Camera,
  Check,
  Code2,
  Copy,
  Cpu,
  Download,
  Eye,
  Gauge,
  Globe,
  Info,
  Keyboard,
  MessageSquare,
  Mic,
  Orbit,
  Palette,
  RotateCcw,
  Search,
  Settings as SettingsIcon,
  Shield,
  Upload,
  Volume2,
  X,
} from "lucide-react";
import { BrandLogo } from "../components/BrandLogo";
import { isTauriEnv, useFloatingStore, type OrbSizePreset } from "../floating/floatingStore";
import { backendClient } from "../services/backendClient";
import { useAssistantStore } from "../stores/assistantStore";
import { isLightThemeId } from "../theme/themeEngine";
import type { FullAppSettings, SettingsCategoryId } from "../types/assistant";
import { AppearanceSection, OrbCustomizationSection } from "./AppearanceAndOrbSections";
import { formatPlatformShortcut } from "../utils/platform";
import {
  SectionHeader,
  SettingCard,
  SettingRow,
  SliderControl,
  ToggleSwitch,
} from "./SettingsControls";

const SHORTCUT_LABELS: Record<string, { label: string; scope: "Global" | "App" }> = {
  toggle_floating: { label: "Summon / Hide Floating Orb", scope: "Global" },
  open_desktop: { label: "Open Full Desktop Window", scope: "Global" },
  toggle_mic: { label: "Mute / Unmute Microphone", scope: "Global" },
  hide_assistant: { label: "Hide Assistant to Menu Bar", scope: "Global" },
  capture_screenshot: { label: "Capture Screen to Chat", scope: "Global" },
  switch_personality: { label: "Switch J.A.R.V.I.S. / FRIDAY", scope: "Global" },
  new_chat: { label: "New Conversation", scope: "App" },
  search_conversations: { label: "Search Conversations", scope: "App" },
  open_settings: { label: "Open Settings", scope: "App" },
  open_memory: { label: "Open Memory Dashboard", scope: "App" },
};

const RESERVED_SYSTEM_COMBOS = new Set([
  "Meta+KeyQ",
  "Meta+KeyW",
  "Meta+KeyH",
  "Meta+Space",
  "Meta+Tab",
  "Control+Space",
]);

function formatComboDisplay(combo: string): string {
  return formatPlatformShortcut(combo);
}

const NAV_ITEMS: Array<{
  id: SettingsCategoryId;
  label: string;
  icon: typeof SettingsIcon;
  keywords: string;
}> = [
  { id: "general", label: "General", icon: SettingsIcon, keywords: "startup login mode personality greeting" },
  { id: "appearance", label: "Appearance", icon: Palette, keywords: "theme midnight ivory grey winter charcoal snow system starlight particles" },
  { id: "orb", label: "Orb Customization", icon: Orbit, keywords: "colour color preset wheel hex rgb glow animation motion" },
  { id: "ai", label: "AI Models & Performance", icon: Cpu, keywords: "ollama model temperature context language performance fast balanced maximum automatic" },
  { id: "voice", label: "Voice & Audio", icon: Volume2, keywords: "tts kokoro speed volume device preview speech" },
  { id: "mic", label: "Mic & Wake Words", icon: Mic, keywords: "microphone vad noise echo wake hey jarvis friday speaker shift interrupt" },
  { id: "floating", label: "Floating Assistant", icon: AppWindow, keywords: "float orb opacity snap bubbles capture fullscreen" },
  { id: "chat", label: "Chat & History", icon: MessageSquare, keywords: "font spacing width timestamps scroll markdown code enter" },
  { id: "privacy", label: "Privacy & Permissions", icon: Shield, keywords: "memory autonomy permissions camera mic screen folders notifications consent" },
  { id: "browser", label: "Browser & Privacy", icon: Globe, keywords: "chrome tabs comparison research search download playwright domain block privacy automation diagnostics" },
  { id: "vision", label: "Camera & Vision", icon: Camera, keywords: "camera resolution mirror ocr screenshot" },
  { id: "shortcuts", label: "Shortcuts", icon: Keyboard, keywords: "hotkey keybind shortcut keyboard" },
  { id: "performance", label: "Performance", icon: Gauge, keywords: "fps quality battery metal gpu particles" },
  { id: "system", label: "System", icon: Cpu, keywords: "hardware processor cpu ram memory gpu metal cuda vram storage ollama" },
  { id: "developer", label: "Developer", icon: Code2, keywords: "debug logs diagnostics backend ollama" },
  { id: "about", label: "About", icon: Info, keywords: "version logo phase credits open source" },
];

export default function SettingsModal() {
  const settingsOpen = useAssistantStore((s) => s.settingsOpen);
  const setSettingsOpen = useAssistantStore((s) => s.setSettingsOpen);
  const appSettings = useAssistantStore((s) => s.appSettings);
  const settingsRuntime = useAssistantStore((s) => s.settingsRuntime);
  const section = useAssistantStore((s) => s.settingsSection);
  const setSection = useAssistantStore((s) => s.setSettingsSection);
  const previewSettings = useAssistantStore((s) => s.previewSettings);
  const setPreviewSettings = useAssistantStore((s) => s.setPreviewSettings);
  const previewOrbState = useAssistantStore((s) => s.previewOrbState);
  const setPreviewOrbState = useAssistantStore((s) => s.setPreviewOrbState);
  const resolvedTheme = useAssistantStore((s) => s.resolvedTheme);
  const setActiveDashboard = useAssistantStore((s) => s.setActiveDashboard);
  const backendConnected = useAssistantStore((s) => s.backendConnected);
  const ollama = useAssistantStore((s) => s.ollama);
  const personality = useAssistantStore((s) => s.personality);

  const floatingPrefs = useFloatingStore((s) => s.prefs);
  const updateFloatingPrefs = useFloatingStore((s) => s.updatePrefs);

  const [searchQuery, setSearchQuery] = useState("");
  const [notice, setNotice] = useState<string | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [confirmResetAll, setConfirmResetAll] = useState(false);
  const [previewingVoice, setPreviewingVoice] = useState<"jarvis" | "friday" | null>(null);
  const [micTesting, setMicTesting] = useState(false);
  const [micTestLevel, setMicTestLevel] = useState<number>(0);
  const [micTestStatus, setMicTestStatus] = useState<string | null>(null);
  const micTestCancelledRef = useRef(false);
  const [showDevOptions, setShowDevOptions] = useState(false);
  const [capturingShortcutId, setCapturingShortcutId] = useState<string | null>(null);
  const [visionPerms, setVisionPerms] = useState<{
    camera?: boolean;
    screen_recording?: boolean;
    accessibility?: boolean;
  } | null>(null);
  const [visionInfo, setVisionInfo] = useState<import("../types/assistant").VisionStatus | null>(null);
  const [camerasList, setCamerasList] = useState<Array<{ index: number; name: string; category?: string }>>([]);
  const [cameraPreviewUrl, setCameraPreviewUrl] = useState<string | null>(null);
  const [cameraTesting, setCameraTesting] = useState(false);
  const [cameraTestNotice, setCameraTestNotice] = useState<string | null>(null);
  const [hwProfile, setHwProfile] = useState<import("../types/assistant").HardwareIntelligenceProfile | null>(null);
  const [hwRefreshing, setHwRefreshing] = useState(false);
  const [modelRecs, setModelRecs] = useState<import("../types/assistant").ModelRecommendationReport | null>(null);
  const [modelRecStatus, setModelRecStatus] = useState<string | null>(null);
  const [permRecords, setPermRecords] = useState<import("../types/assistant").ManagedPermissionRecord[] | null>(null);
  const [authFolders, setAuthFolders] = useState<Array<{ path: string; access: "read_only" | "read_write"; label: string; exists: boolean }> | null>(null);
  const [newFolderPath, setNewFolderPath] = useState("");
  const [newFolderAccess, setNewFolderAccess] = useState<"read_only" | "read_write">("read_only");
  const importInputRef = useRef<HTMLInputElement | null>(null);

  useEffect(() => {
    if (!settingsOpen) {
      micTestCancelledRef.current = true;
      setMicTesting(false);
      setMicTestLevel(0);
      setMicTestStatus(null);
      if (cameraTesting) {
        setCameraTesting(false);
        setCameraPreviewUrl(null);
        void backendClient.stopVisionCamera().catch(() => {});
      }
      setCameraTestNotice(null);
      setPreviewSettings(null);
      setPreviewOrbState(null);
      setCapturingShortcutId(null);
      return;
    }
    void backendClient.loadFullSettings();
    void backendClient
      .getVisionStatus()
      .then((st) => {
        setVisionPerms(st.permissions || null);
        setVisionInfo(st);
      })
      .catch(() => {});
    void backendClient
      .listVisionCameras()
      .then((res) => setCamerasList((res.cameras || []).map((c) => ({ index: c.index, name: c.name }))))
      .catch(() => {});
  }, [settingsOpen, setPreviewSettings, setPreviewOrbState]);

  // Interactive shortcut recorder listener
  useEffect(() => {
    if (!capturingShortcutId || !appSettings) return;
    const onKeyDown = (e: KeyboardEvent) => {
      e.preventDefault();
      e.stopPropagation();
      if (e.key === "Escape") {
        setCapturingShortcutId(null);
        return;
      }
      if (["Meta", "Alt", "Control", "Shift"].includes(e.key)) return;
      const mods: string[] = [];
      if (e.metaKey) mods.push("Meta");
      if (e.altKey) mods.push("Alt");
      if (e.ctrlKey) mods.push("Control");
      if (e.shiftKey) mods.push("Shift");
      if (mods.length === 0) {
        setError("Include at least one modifier key (⌘, ⌥, ⌃, or ⇧).");
        return;
      }
      const combo = `${mods.join("+")}+${e.code}`;
      const existingDup = Object.entries(appSettings.shortcuts.bindings).find(
        ([k, v]) => k !== capturingShortcutId && v === combo
      );
      if (existingDup) {
        setError(`Shortcut ${formatComboDisplay(combo)} is already assigned to "${SHORTCUT_LABELS[existingDup[0]]?.label || existingDup[0]}".`);
        return;
      }
      if (RESERVED_SYSTEM_COMBOS.has(combo)) {
        setError(`Shortcut ${formatComboDisplay(combo)} conflicts with a reserved macOS shortcut.`);
        return;
      }
      const nextBindings = {
        ...appSettings.shortcuts.bindings,
        [capturingShortcutId]: combo,
      };
      setError(null);
      setCapturingShortcutId(null);
      void backendClient.patchFullSettings({ shortcuts: { bindings: nextBindings } }).then(() => {
        if (isTauriEnv()) {
          void invoke("update_global_shortcuts", { bindings: nextBindings }).catch(() => {});
        }
        setNotice(`Updated shortcut to ${formatComboDisplay(combo)}.`);
      });
    };
    window.addEventListener("keydown", onKeyDown, true);
    return () => window.removeEventListener("keydown", onKeyDown, true);
  }, [capturingShortcutId, appSettings]);

  const filteredNav = useMemo(() => {
    const q = searchQuery.trim().toLowerCase();
    if (!q) return NAV_ITEMS;
    return NAV_ITEMS.filter(
      (n) => n.label.toLowerCase().includes(q) || n.keywords.toLowerCase().includes(q)
    );
  }, [searchQuery]);

  if (!settingsOpen) return null;

  const currentDraft = previewSettings || appSettings;

  const patchCategory = async (
    category: keyof FullAppSettings,
    patch: Record<string, unknown>,
    note?: string
  ) => {
    setError(null);
    try {
      await backendClient.patchFullSettings({ [category]: patch });
      if (note) {
        setNotice(note);
        window.setTimeout(() => setNotice(null), 2400);
      }
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to save setting.");
    }
  };

  const applyStagedVisualPreview = async () => {
    if (!previewSettings) return;
    setError(null);
    try {
      await backendClient.patchFullSettings({
        appearance: previewSettings.appearance,
        orb: previewSettings.orb,
      });
      setPreviewSettings(null);
      setPreviewOrbState(null);
      setNotice("Appearance & orb customization applied.");
      window.setTimeout(() => setNotice(null), 2400);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to apply visual settings.");
    }
  };

  const cancelStagedVisualPreview = () => {
    setPreviewSettings(null);
    setPreviewOrbState(null);
  };

  const stageVisualUpdate = (updater: (prev: FullAppSettings) => FullAppSettings) => {
    if (!currentDraft) return;
    setPreviewSettings(updater(currentDraft));
  };

  const handleResetCategory = async (cat: string) => {
    setPreviewSettings(null);
    setPreviewOrbState(null);
    await backendClient.resetFullSettings(cat);
    setNotice(`Restored defaults for ${cat}.`);
    window.setTimeout(() => setNotice(null), 2400);
  };

  const handleExport = async () => {
    try {
      const payload = await backendClient.exportFullSettings();
      await backendClient.saveCodeFile(
        `jarvis-settings-${new Date().toISOString().slice(0, 10)}.json`,
        JSON.stringify(payload, null, 2)
      );
      setNotice("Settings exported cleanly.");
    } catch (err) {
      setError(err instanceof Error ? err.message : "Export failed.");
    }
  };

  const handleImport = async (e: React.ChangeEvent<HTMLInputElement>) => {
    const file = e.target.files?.[0];
    e.target.value = "";
    if (!file) return;
    try {
      const text = await file.text();
      const parsed = JSON.parse(text) as Record<string, unknown>;
      await backendClient.importFullSettings(parsed);
      setPreviewSettings(null);
      setNotice("Settings imported & applied.");
    } catch (err) {
      setError(err instanceof Error ? err.message : "Invalid settings JSON file.");
    }
  };

  const isVisualPreviewSection = section === "appearance" || section === "orb";
  const isLightTheme = isLightThemeId(resolvedTheme);

  return (
    <div
      role="dialog"
      aria-label="J.A.R.V.I.S. Settings"
      className={`fixed inset-0 z-40 flex items-center justify-center p-4 sm:p-6 ${
        isVisualPreviewSection
          ? isLightTheme
            ? "bg-[rgba(24,23,19,0.16)] pointer-events-auto"
            : "bg-black/25 pointer-events-auto"
          : isLightTheme
          ? "bg-[rgba(24,23,19,0.28)] backdrop-blur-md"
          : "bg-black/60 backdrop-blur-md"
      }`}
    >
      <div className="w-full max-w-5xl h-[86vh] max-h-[780px] rounded-3xl bg-neutral-950/94 backdrop-blur-2xl border border-white/12 shadow-[0_24px_80px_rgba(0,0,0,0.65)] flex overflow-hidden">
        {/* Left Navigation Sidebar */}
        <aside className="w-56 sm:w-60 shrink-0 border-r border-white/10 bg-neutral-950/70 flex flex-col">
          <div className="p-4 flex items-center gap-2.5 border-b border-white/10">
            <BrandLogo size="sm" />
            <div className="min-w-0">
              <div className="text-xs font-semibold text-white truncate">J.A.R.V.I.S.</div>
              <div className="text-[10px] text-neutral-400">Preferences</div>
            </div>
          </div>

          <div className="p-3">
            <div className="relative">
              <Search size={13} className="absolute left-2.5 top-1/2 -translate-y-1/2 text-neutral-500" />
              <input
                type="text"
                value={searchQuery}
                onChange={(e) => setSearchQuery(e.target.value)}
                placeholder="Search settings..."
                className="w-full rounded-xl bg-black/35 border border-white/10 pl-8 pr-3 py-1.5 text-xs text-white placeholder-neutral-500 focus:outline-none"
              />
            </div>
          </div>

          <nav className="flex-1 overflow-y-auto thin-scrollbar px-2 space-y-0.5">
            {filteredNav.map(({ id, label, icon: Icon }) => {
              const active = section === id;
              return (
                <button
                  key={id}
                  type="button"
                  onClick={() => {
                    if (section !== id && previewSettings) {
                      setPreviewSettings(null);
                      setPreviewOrbState(null);
                    }
                    setSection(id);
                  }}
                  className={`w-full flex items-center gap-2.5 px-3 py-2 rounded-xl text-xs transition-colors cursor-pointer ${
                    active
                      ? "bg-sky-500/15 text-sky-200 border border-sky-400/35"
                      : "text-neutral-300 hover:bg-white/[0.06] border border-transparent"
                  }`}
                >
                  <Icon size={14} className={active ? "text-sky-300" : "text-neutral-400"} />
                  <span className="truncate">{label}</span>
                </button>
              );
            })}
          </nav>

          <div className="p-3 border-t border-white/10 space-y-1.5">
            <div className="grid grid-cols-2 gap-1.5">
              <button
                type="button"
                onClick={() => void handleExport()}
                className="flex items-center justify-center gap-1 px-2 py-1.5 rounded-xl text-[11px] bg-white/[0.06] hover:bg-white/[0.12] border border-white/10 text-neutral-300 cursor-pointer"
              >
                <Download size={12} />
                Export
              </button>
              <button
                type="button"
                onClick={() => importInputRef.current?.click()}
                className="flex items-center justify-center gap-1 px-2 py-1.5 rounded-xl text-[11px] bg-white/[0.06] hover:bg-white/[0.12] border border-white/10 text-neutral-300 cursor-pointer"
              >
                <Upload size={12} />
                Import
              </button>
              <input
                ref={importInputRef}
                type="file"
                accept=".json,application/json"
                onChange={handleImport}
                className="hidden"
              />
            </div>

            <button
              type="button"
              onClick={() => setConfirmResetAll(true)}
              className="w-full flex items-center justify-center gap-1.5 px-2.5 py-1.5 rounded-xl text-[11px] bg-rose-500/10 hover:bg-rose-500/20 border border-rose-500/25 text-rose-300 cursor-pointer"
            >
              <RotateCcw size={12} />
              Restore All Defaults
            </button>
          </div>
        </aside>

        {/* Right Content Pane */}
        <div className="flex-1 flex flex-col min-w-0">
          <div className="shrink-0 flex items-center justify-between px-6 py-3.5 border-b border-white/10">
            <span className="text-xs font-medium text-neutral-400">
              {NAV_ITEMS.find((n) => n.id === section)?.label || "Settings"}
            </span>
            <button
              type="button"
              onClick={() => {
                setPreviewSettings(null);
                setPreviewOrbState(null);
                setSettingsOpen(false);
              }}
              className="p-1.5 rounded-xl text-neutral-400 hover:text-white hover:bg-white/10 cursor-pointer"
              aria-label="Close settings"
            >
              <X size={16} />
            </button>
          </div>

          <div className="flex-1 overflow-y-auto thin-scrollbar px-6 py-5 space-y-4">
            {notice && (
              <div className="rounded-xl bg-emerald-500/15 border border-emerald-400/35 px-3 py-2 text-xs text-emerald-200 flex items-center justify-between">
                <span>{notice}</span>
                <button type="button" onClick={() => setNotice(null)} className="cursor-pointer">
                  <X size={12} />
                </button>
              </div>
            )}
            {error && (
              <div className="rounded-xl bg-rose-500/15 border border-rose-400/35 px-3 py-2 text-xs text-rose-200 flex items-center justify-between">
                <span>{error}</span>
                <button type="button" onClick={() => setError(null)} className="cursor-pointer">
                  <X size={12} />
                </button>
              </div>
            )}

            {confirmResetAll && (
              <div className="rounded-2xl bg-neutral-900 border border-rose-500/40 p-4 flex flex-wrap items-center justify-between gap-3">
                <p className="text-xs text-neutral-200">
                  Restore all settings to factory defaults? Personal memories, conversations, voice profiles, and attachments will NOT be deleted.
                </p>
                <div className="flex items-center gap-2">
                  <button
                    type="button"
                    onClick={() => setConfirmResetAll(false)}
                    className="px-3 py-1.5 rounded-xl text-xs bg-white/10 text-neutral-200 cursor-pointer"
                  >
                    Cancel
                  </button>
                  <button
                    type="button"
                    onClick={async () => {
                      await backendClient.resetFullSettings();
                      setPreviewSettings(null);
                      setConfirmResetAll(false);
                      setNotice("All preferences restored. Personal data preserved.");
                    }}
                    className="px-3 py-1.5 rounded-xl text-xs bg-rose-500/30 border border-rose-400/45 text-rose-100 cursor-pointer"
                  >
                    Confirm Restore
                  </button>
                </div>
              </div>
            )}

            {!currentDraft ? (
              <div className="py-12 text-center text-xs text-neutral-400">
                Loading preferences...
              </div>
            ) : (
              <>
                {section === "general" && (
                  <div className="space-y-4">
                    <SectionHeader
                      title="General"
                      description="Startup mode, login behavior, default personality, and window lifecycle."
                      onResetCategory={() => void handleResetCategory("general")}
                    />
                    <SettingCard>
                      <SettingRow
                        label="Greeting Name"
                        description="Name displayed in time-of-day greetings on a new chat (leave blank to use default)."
                      >
                        <input
                          type="text"
                          value={currentDraft.general.display_name ?? ""}
                          placeholder="e.g. Alex"
                          maxLength={64}
                          onChange={(e) =>
                            void patchCategory("general", { display_name: e.target.value })
                          }
                          className="w-40 rounded-xl bg-black/40 border border-white/10 px-2.5 py-1.5 text-xs text-white placeholder-neutral-500 focus:outline-none focus:border-sky-400/50"
                        />
                      </SettingRow>
                      <SettingRow label="Launch at Login" description="Automatically start J.A.R.V.I.S. when signing in.">
                        <ToggleSwitch
                          checked={currentDraft.general.launch_at_login}
                          onChange={(v) => void patchCategory("general", { launch_at_login: v })}
                        />
                      </SettingRow>
                      <SettingRow label="Startup Mode" restartRequired description="Choose how J.A.R.V.I.S. opens on launch.">
                        <select
                          value={currentDraft.general.startup_mode}
                          onChange={(e) => void patchCategory("general", { startup_mode: e.target.value })}
                          className="rounded-xl bg-black/40 border border-white/10 px-2.5 py-1.5 text-xs text-white"
                        >
                          <option value="desktop">Full Desktop Window</option>
                          <option value="floating">Floating Assistant Orb</option>
                          <option value="background">Menu Bar Only (Background)</option>
                          <option value="remember">Remember Previous Mode</option>
                        </select>
                      </SettingRow>
                      <SettingRow label="Start Minimized" restartRequired>
                        <ToggleSwitch
                          checked={currentDraft.general.start_minimized}
                          onChange={(v) => void patchCategory("general", { start_minimized: v })}
                        />
                      </SettingRow>
                      <SettingRow label="Default Personality">
                        <select
                          value={currentDraft.general.default_personality}
                          onChange={(e) => void patchCategory("general", { default_personality: e.target.value })}
                          className="rounded-xl bg-black/40 border border-white/10 px-2.5 py-1.5 text-xs text-white"
                        >
                          <option value="jarvis">J.A.R.V.I.S.</option>
                          <option value="friday">FRIDAY</option>
                        </select>
                      </SettingRow>
                      <SettingRow label="Remember Last Active Personality">
                        <ToggleSwitch
                          checked={currentDraft.general.remember_last_personality}
                          onChange={(v) => void patchCategory("general", { remember_last_personality: v })}
                        />
                      </SettingRow>
                      <SettingRow
                        label="Personal Chrome for YouTube"
                        description="Open and control YouTube videos (search, play/pause, next, scroll) in your signed-in Google Chrome instead of the isolated browser."
                      >
                        <ToggleSwitch
                          checked={currentDraft.general.personal_chrome_youtube ?? true}
                          onChange={(v) => void patchCategory("general", { personal_chrome_youtube: v })}
                        />
                      </SettingRow>
                      <SettingRow
                        label="Max Download Size (MB)"
                        description="Safety limit for direct document downloads (default 50 MB)."
                      >
                        <input
                          type="number"
                          min={5}
                          max={200}
                          value={currentDraft.general.max_download_mb ?? 50}
                          onChange={(e) =>
                            void patchCategory("general", {
                              max_download_mb: Math.max(5, Math.min(200, Number(e.target.value) || 50)),
                            })
                          }
                          className="w-20 rounded-xl bg-black/40 border border-white/10 px-2.5 py-1 text-xs text-white text-right"
                        />
                      </SettingRow>
                      <SettingRow
                        label="Extra Download Folders"
                        description="Comma-separated paths scanned on demand alongside ~/Downloads."
                      >
                        <input
                          type="text"
                          value={(currentDraft.general.download_directories ?? []).join(", ")}
                          placeholder="~/Documents/CourseDownloads"
                          onChange={(e) =>
                            void patchCategory("general", {
                              download_directories: e.target.value
                                .split(",")
                                .map((s) => s.trim())
                                .filter(Boolean),
                            })
                          }
                          className="w-48 rounded-xl bg-black/40 border border-white/10 px-2.5 py-1 text-xs text-white placeholder-neutral-500"
                        />
                      </SettingRow>
                      <SettingRow label="Restore Previous Conversation" description="Reopen your most recent conversation on startup.">
                        <ToggleSwitch
                          checked={currentDraft.general.restore_last_conversation}
                          onChange={(v) => void patchCategory("general", { restore_last_conversation: v })}
                        />
                      </SettingRow>
                      <SettingRow label="When Closing Main Window" description="Choose between hiding to menu bar or quitting completely.">
                        <select
                          value={currentDraft.general.close_behavior}
                          onChange={(e) => void patchCategory("general", { close_behavior: e.target.value })}
                          className="rounded-xl bg-black/40 border border-white/10 px-2.5 py-1.5 text-xs text-white"
                        >
                          <option value="quit">Quit Application</option>
                          <option value="minimize_to_tray">Hide to Menu Bar</option>
                        </select>
                      </SettingRow>
                      <SettingRow label="Opening Orb Convergence Animation">
                        <ToggleSwitch
                          checked={currentDraft.general.opening_animation}
                          onChange={(v) => void patchCategory("general", { opening_animation: v })}
                        />
                      </SettingRow>
                      <SettingRow label="Spoken Startup Greeting">
                        <ToggleSwitch
                          checked={currentDraft.general.startup_greeting}
                          onChange={(v) => void patchCategory("general", { startup_greeting: v })}
                        />
                      </SettingRow>
                    </SettingCard>
                  </div>
                )}

                {section === "appearance" && (
                  <AppearanceSection
                    draft={currentDraft}
                    resolvedIsLight={isLightThemeId(resolvedTheme)}
                    previewState={previewOrbState}
                    onSelectPreviewState={setPreviewOrbState}
                    hasPendingChanges={Boolean(previewSettings)}
                    onStageChange={stageVisualUpdate}
                    onApply={() => void applyStagedVisualPreview()}
                    onCancel={cancelStagedVisualPreview}
                    onResetCategory={() => void handleResetCategory("appearance")}
                  />
                )}

                {section === "orb" && (
                  <OrbCustomizationSection
                    draft={currentDraft}
                    previewState={previewOrbState}
                    onSelectPreviewState={setPreviewOrbState}
                    hasPendingChanges={Boolean(previewSettings)}
                    onStageChange={stageVisualUpdate}
                    onApply={() => void applyStagedVisualPreview()}
                    onCancel={cancelStagedVisualPreview}
                    onResetCategory={() => void handleResetCategory("orb")}
                  />
                )}

                {section === "ai" && (
                  <div className="space-y-4">
                    {(() => {
                      const recReport = modelRecs || settingsRuntime?.model_recommendations || null;
                      const llmList = recReport?.components?.llm || [];
                      const curEval = llmList.find((item) => item.runtime_name === currentDraft.ai.active_model) || recReport?.active_llm_status;
                      const recEval = recReport?.recommended_llm_status;
                      return (
                        <>
                          <div className="flex items-start justify-between gap-3">
                            <SectionHeader
                              title="AI Models & Performance"
                              description="Hardware-aware local model selection, performance profile, runtime compatibility, and rollback safety."
                              onResetCategory={() => void handleResetCategory("ai")}
                            />
                            <button
                              type="button"
                              onClick={() => {
                                void backendClient
                                  .getModelRecommendations(true, currentDraft.ai.performance_profile || "balanced")
                                  .then((rep) => {
                                    setModelRecs(rep);
                                    setModelRecStatus("Compatibility refreshed from current hardware.");
                                  })
                                  .catch((e) => setModelRecStatus(String(e)));
                              }}
                              className="rounded-xl border border-white/10 bg-white/5 hover:bg-white/10 px-3 py-1.5 text-xs text-white/85 whitespace-nowrap cursor-pointer"
                            >
                              Refresh Compatibility
                            </button>
                          </div>
                          <SettingCard>
                            <SettingRow label="Ollama Connection">
                              <span className={`px-2.5 py-1 rounded-lg text-[11px] border ${
                                settingsRuntime?.ollama.reachable ?? ollama.reachable
                                  ? "bg-emerald-500/15 border-emerald-400/35 text-emerald-300"
                                  : "bg-rose-500/15 border-rose-400/35 text-rose-300"
                              }`}>
                                {(settingsRuntime?.ollama.reachable ?? ollama.reachable) ? "Connected (Localhost)" : "Offline"}
                              </span>
                            </SettingRow>
                            <SettingRow
                              label="Automatic Model Selection"
                              description="Keep manual control by default or automatically align installed local models with your hardware."
                            >
                              <ToggleSwitch
                                checked={(currentDraft.ai.selection_mode || "manual") === "automatic"}
                                onChange={(v) =>
                                  void patchCategory("ai", { selection_mode: v ? "automatic" : "manual" })
                                }
                              />
                            </SettingRow>
                            <SettingRow label="Performance Mode" description="Fast minimizes latency, Balanced suits daily use, Maximum favors depth where memory permits.">
                              <select
                                value={currentDraft.ai.performance_profile || "balanced"}
                                onChange={(e) => {
                                  const nextProf = e.target.value as "fast" | "balanced" | "maximum_intelligence";
                                  void patchCategory("ai", { performance_profile: nextProf });
                                  void backendClient
                                    .getModelRecommendations(false, nextProf)
                                    .then((rep) => setModelRecs(rep))
                                    .catch(() => {});
                                }}
                                className="rounded-xl bg-black/40 border border-white/10 px-2.5 py-1.5 text-xs text-white"
                              >
                                <option value="fast">Fast</option>
                                <option value="balanced">Balanced (Default)</option>
                                <option value="maximum_intelligence">Maximum Intelligence</option>
                              </select>
                            </SettingRow>
                            <SettingRow
                              label="Language Model"
                              description={
                                curEval
                                  ? `${curEval.status_label} · ${curEval.acceleration_used} · ~${curEval.estimated_runtime_memory_gb} GB est.`
                                  : "Installed local Ollama models (no automatic downloads)."
                              }
                            >
                              <select
                                value={currentDraft.ai.active_model}
                                onChange={(e) => void patchCategory("ai", { active_model: e.target.value })}
                                className="rounded-xl bg-black/40 border border-white/10 px-2.5 py-1.5 text-xs text-white max-w-[200px]"
                              >
                                {(settingsRuntime?.ollama.available_models?.length
                                  ? Array.from(new Set([...settingsRuntime.ollama.available_models, currentDraft.ai.active_model]))
                                  : [currentDraft.ai.active_model]
                                ).map((m) => {
                                  const ev = llmList.find((item) => item.runtime_name === m);
                                  return (
                                    <option key={m} value={m}>
                                      {m}{ev ? ` (${ev.status_label})` : ""}
                                    </option>
                                  );
                                })}
                              </select>
                            </SettingRow>
                            {recEval && (
                              <SettingRow
                                label={`Hardware Recommendation (${recEval.model_id})`}
                                description={recEval.explanation}
                              >
                                <span className="rounded-full bg-white/10 px-2.5 py-1 text-[11px] text-white/85 whitespace-nowrap">
                                  {recEval.status_label}
                                </span>
                              </SettingRow>
                            )}
                            {recReport && (
                              <SettingRow
                                label="Active Components Summary"
                                description={`ASR: ${recReport.current_configuration?.asr || "vaani-1-asr"} · TTS: ${recReport.current_configuration?.tts || "auto"} · Vision: ${recReport.current_configuration?.vision || "qwen3-vl:4b"} · Embed: ${recReport.current_configuration?.embeddings || "nomic-embed-text"}`}
                              >
                                <span className="text-[11px] text-white/70 whitespace-nowrap">
                                  {recReport.memory_budget ? `~${recReport.memory_budget.estimated_peak_total_gb} GB peak` : ""}
                                </span>
                              </SettingRow>
                            )}
                            <SettingRow
                              label="Safe Configuration Actions"
                              description={modelRecStatus || (recReport?.embedding_compatibility?.message || "Validate before applying; previous working setup stays recoverable.")}
                            >
                              <div className="flex items-center gap-2">
                                <button
                                  type="button"
                                  onClick={() => {
                                    void backendClient
                                      .applyModelConfiguration({
                                        active_model: currentDraft.ai.active_model,
                                        performance_profile: currentDraft.ai.performance_profile || "balanced",
                                        selection_mode: currentDraft.ai.selection_mode || "manual",
                                        num_ctx: currentDraft.ai.num_ctx,
                                      })
                                      .then((res) => setModelRecStatus(res.message))
                                      .catch((e) => setModelRecStatus(String(e)));
                                  }}
                                  className="rounded-xl border border-sky-400/35 bg-sky-500/15 hover:bg-sky-500/25 px-2.5 py-1.5 text-[11px] text-sky-100 whitespace-nowrap cursor-pointer"
                                >
                                  Apply Config
                                </button>
                                <button
                                  type="button"
                                  onClick={() => {
                                    void backendClient
                                      .rollbackModelConfiguration()
                                      .then((res) => setModelRecStatus(res.message))
                                      .catch((e) => setModelRecStatus(String(e)));
                                  }}
                                  className="rounded-xl border border-white/10 bg-white/5 hover:bg-white/10 px-2.5 py-1.5 text-[11px] text-white/80 whitespace-nowrap cursor-pointer"
                                >
                                  Restore Previous
                                </button>
                              </div>
                            </SettingRow>
                          </SettingCard>
                        </>
                      );
                    })()}
                    <SettingCard>
                      <SettingRow
                        label="Context Window (num_ctx)"
                        description={
                          currentDraft.ai.num_ctx > 16384
                            ? "High context increases unified memory usage on 16 GB systems."
                            : "Recommended: 8,192 tokens for 16 GB Apple Silicon."
                        }
                      >
                        <SliderControl
                          value={currentDraft.ai.num_ctx}
                          min={2048}
                          max={32768}
                          step={1024}
                          onChange={(v) => void patchCategory("ai", { num_ctx: Math.round(v) })}
                          format={(v) => `${Math.round(v / 1024)}K`}
                        />
                      </SettingRow>
                      <SettingRow label="Temperature">
                        <SliderControl
                          value={currentDraft.ai.temperature}
                          min={0}
                          max={1.5}
                          onChange={(v) => void patchCategory("ai", { temperature: v })}
                          format={(v) => v.toFixed(2)}
                        />
                      </SettingRow>
                      <SettingRow label="Top-P">
                        <SliderControl
                          value={currentDraft.ai.top_p}
                          min={0.1}
                          max={1.0}
                          onChange={(v) => void patchCategory("ai", { top_p: v })}
                          format={(v) => v.toFixed(2)}
                        />
                      </SettingRow>
                      <SettingRow label="Max Response Length">
                        <SliderControl
                          value={currentDraft.ai.num_predict}
                          min={128}
                          max={4096}
                          step={128}
                          onChange={(v) => void patchCategory("ai", { num_predict: Math.round(v) })}
                          format={(v) => `${Math.round(v)}`}
                        />
                      </SettingRow>
                      <SettingRow label="Response Style">
                        <select
                          value={currentDraft.ai.response_style}
                          onChange={(e) => void patchCategory("ai", { response_style: e.target.value })}
                          className="rounded-xl bg-black/40 border border-white/10 px-2.5 py-1.5 text-xs text-white"
                        >
                          <option value="concise">Concise</option>
                          <option value="balanced">Balanced</option>
                          <option value="detailed">Detailed</option>
                          <option value="technical">Technical</option>
                          <option value="custom">Custom</option>
                        </select>
                      </SettingRow>
                      <SettingRow label="Preferred Response Language">
                        <select
                          value={currentDraft.ai.response_language}
                          onChange={(e) => void patchCategory("ai", { response_language: e.target.value })}
                          className="rounded-xl bg-black/40 border border-white/10 px-2.5 py-1.5 text-xs text-white"
                        >
                          <option value="auto">Automatic</option>
                          <option value="en">English</option>
                          <option value="hi">Hindi</option>
                          <option value="hinglish">Hinglish</option>
                        </select>
                      </SettingRow>
                    </SettingCard>

                    <div className="rounded-2xl bg-neutral-900/60 border border-neutral-800/80 p-4 space-y-2">
                      <label className="text-xs font-medium text-neutral-100">
                        Custom Instructions
                      </label>
                      <textarea
                        value={currentDraft.ai.custom_instructions}
                        onChange={(e) =>
                          void patchCategory("ai", { custom_instructions: e.target.value })
                        }
                        rows={3}
                        placeholder="Optional instructions appended cleanly to assistant prompts..."
                        className="w-full rounded-xl bg-black/35 border border-white/10 px-3 py-2 text-xs text-white placeholder-neutral-500"
                      />
                    </div>
                  </div>
                )}

                {section === "voice" && (
                  <div className="space-y-4">
                    <SectionHeader
                      title="Voice & Speech"
                      description="Multi-engine expressive TTS (Qwen3-TTS, Chatterbox Multilingual, Kokoro-82M, macOS Native), speeds, volumes, and live previews."
                      onResetCategory={() => void handleResetCategory("voice")}
                    />
                    <div className="rounded-xl bg-neutral-900/55 border border-white/10 px-3 py-2 text-[11px] text-neutral-400 space-y-1.5">
                      <div>
                        Note: Qwen3-TTS 0.6B native English presets use Ryan/Aiden (no built-in UK accent preset; Ryan + calm instruct approximates J.A.R.V.I.S.). Kokoro-82M uses fixed voice profiles.
                      </div>
                      {settingsRuntime?.tts_engines && (
                        <div className="flex flex-wrap gap-1.5 pt-0.5">
                          {Object.entries(settingsRuntime.tts_engines).map(([key, info]) => (
                            <span
                              key={key}
                              title={info.role}
                              className={`inline-flex items-center gap-1 rounded-full px-2 py-0.5 text-[10px] border ${
                                info.available
                                  ? "border-emerald-500/35 bg-emerald-500/10 text-emerald-300"
                                  : "border-amber-500/35 bg-amber-500/10 text-amber-300"
                              }`}
                            >
                              {info.label}: {info.available ? "Ready" : "Unavailable"}
                            </span>
                          ))}
                        </div>
                      )}
                    </div>

                    <SettingCard>
                      <SettingRow
                        label="Voice Engine"
                        description="Automatic routes English to Qwen3-TTS and Hindi/Hinglish to Chatterbox Multilingual."
                      >
                        <select
                          value={currentDraft.voice.tts_engine || "auto"}
                          onChange={(e) =>
                            void patchCategory("voice", {
                              tts_engine: e.target.value as typeof currentDraft.voice.tts_engine,
                            })
                          }
                          className="rounded-xl bg-black/40 border border-white/10 px-2.5 py-1.5 text-xs text-white"
                        >
                          <option value="auto">Automatic (Recommended)</option>
                          <option value="qwen3-tts">Qwen3-TTS (Expressive English)</option>
                          <option value="chatterbox">Chatterbox Multilingual (Hindi & Hinglish)</option>
                          <option value="kokoro">Kokoro-82M (Lightweight Fast)</option>
                          <option value="macos">macOS Native</option>
                        </select>
                      </SettingRow>
                      <SettingRow
                        label="Performance Mode"
                        description="Controls speed vs expressive quality and 16 GB unified memory unloading."
                      >
                        <select
                          value={currentDraft.voice.performance_mode || "balanced"}
                          onChange={(e) =>
                            void patchCategory("voice", {
                              performance_mode: e.target.value as typeof currentDraft.voice.performance_mode,
                            })
                          }
                          className="rounded-xl bg-black/40 border border-white/10 px-2.5 py-1.5 text-xs text-white"
                        >
                          <option value="balanced">Balanced</option>
                          <option value="max_quality">Maximum Quality</option>
                          <option value="low_latency">Low Latency (Kokoro)</option>
                          <option value="low_memory">Low Memory</option>
                        </select>
                      </SettingRow>
                      <SettingRow
                        label="Expression Intensity"
                        description={
                          currentDraft.voice.tts_engine === "kokoro" ||
                          currentDraft.voice.tts_engine === "macos"
                            ? "Unavailable for Kokoro/macOS fixed voices (used by Qwen3-TTS & Chatterbox)."
                            : "Applies tone, emphasis, and emotional variation in Qwen3-TTS and Chatterbox."
                        }
                      >
                        {currentDraft.voice.tts_engine === "kokoro" ||
                        currentDraft.voice.tts_engine === "macos" ? (
                          <span className="rounded-lg border border-white/10 bg-white/5 px-2.5 py-1 text-[11px] text-neutral-400">
                            Unavailable
                          </span>
                        ) : (
                          <SliderControl
                            value={currentDraft.voice.expression_intensity ?? 0.55}
                            min={0}
                            max={1}
                            onChange={(v) => void patchCategory("voice", { expression_intensity: v })}
                            format={(v) => `${Math.round(v * 100)}%`}
                          />
                        )}
                      </SettingRow>
                      <SettingRow
                        label="Natural Conversational Expressions"
                        description="Occasionally adds sparing spoken cues without altering saved chat text."
                      >
                        <ToggleSwitch
                          checked={currentDraft.voice.natural_expressions ?? true}
                          onChange={(v) => void patchCategory("voice", { natural_expressions: v })}
                        />
                      </SettingRow>
                      <SettingRow
                        label="Automatic Language Selection"
                        description="Detects English, Hindi, and Hinglish replies automatically."
                      >
                        <ToggleSwitch
                          checked={currentDraft.voice.auto_language_detection ?? true}
                          onChange={(v) => void patchCategory("voice", { auto_language_detection: v })}
                        />
                      </SettingRow>
                    </SettingCard>

                    <SettingCard>
                      <SettingRow label="J.A.R.V.I.S. Voice" description="Default: British Male (bm_george)">
                        <div className="flex items-center gap-2">
                          <select
                            value={currentDraft.voice.jarvis_voice}
                            onChange={(e) => void patchCategory("voice", { jarvis_voice: e.target.value })}
                            className="rounded-xl bg-black/40 border border-white/10 px-2.5 py-1.5 text-xs text-white"
                          >
                            {(settingsRuntime?.voices || []).map((v) => (
                              <option key={v.id} value={v.id}>
                                {v.label}
                              </option>
                            ))}
                          </select>
                          <button
                            type="button"
                            disabled={previewingVoice !== null}
                            onClick={() => {
                              setError(null);
                              setPreviewingVoice("jarvis");
                              void backendClient
                                .previewVoiceSample({
                                  personality_id: "jarvis",
                                  voice: currentDraft.voice.jarvis_voice,
                                  speed: currentDraft.voice.jarvis_speed,
                                  volume: currentDraft.voice.jarvis_volume,
                                })
                                .catch((err) =>
                                  setError(
                                    err instanceof Error
                                      ? err.message
                                      : "Voice preview playback failed."
                                  )
                                )
                                .finally(() => setPreviewingVoice(null));
                            }}
                            className="px-2.5 py-1.5 rounded-xl text-[11px] bg-sky-500/15 border border-sky-400/35 text-sky-200 cursor-pointer disabled:opacity-55"
                          >
                            {previewingVoice === "jarvis" ? "Playing…" : "Preview"}
                          </button>
                        </div>
                      </SettingRow>
                      <SettingRow label="J.A.R.V.I.S. Speaking Speed">
                        <SliderControl
                          value={currentDraft.voice.jarvis_speed}
                          min={0.6}
                          max={1.8}
                          onChange={(v) => void patchCategory("voice", { jarvis_speed: v })}
                          format={(v) => `${v.toFixed(2)}x`}
                        />
                      </SettingRow>
                      <SettingRow label="J.A.R.V.I.S. Volume">
                        <SliderControl
                          value={currentDraft.voice.jarvis_volume}
                          min={0}
                          max={1}
                          onChange={(v) => void patchCategory("voice", { jarvis_volume: v })}
                          format={(v) => `${Math.round(v * 100)}%`}
                        />
                      </SettingRow>

                      <SettingRow label="FRIDAY Voice" description="Default: American Female (af_heart)">
                        <div className="flex items-center gap-2">
                          <select
                            value={currentDraft.voice.friday_voice}
                            onChange={(e) => void patchCategory("voice", { friday_voice: e.target.value })}
                            className="rounded-xl bg-black/40 border border-white/10 px-2.5 py-1.5 text-xs text-white"
                          >
                            {(settingsRuntime?.voices || []).map((v) => (
                              <option key={v.id} value={v.id}>
                                {v.label}
                              </option>
                            ))}
                          </select>
                          <button
                            type="button"
                            disabled={previewingVoice !== null}
                            onClick={() => {
                              setError(null);
                              setPreviewingVoice("friday");
                              void backendClient
                                .previewVoiceSample({
                                  personality_id: "friday",
                                  voice: currentDraft.voice.friday_voice,
                                  speed: currentDraft.voice.friday_speed,
                                  volume: currentDraft.voice.friday_volume,
                                })
                                .catch((err) =>
                                  setError(
                                    err instanceof Error
                                      ? err.message
                                      : "Voice preview playback failed."
                                  )
                                )
                                .finally(() => setPreviewingVoice(null));
                            }}
                            className="px-2.5 py-1.5 rounded-xl text-[11px] bg-pink-500/15 border border-pink-400/35 text-pink-200 cursor-pointer disabled:opacity-55"
                          >
                            {previewingVoice === "friday" ? "Playing…" : "Preview"}
                          </button>
                        </div>
                      </SettingRow>
                      <SettingRow label="FRIDAY Speaking Speed">
                        <SliderControl
                          value={currentDraft.voice.friday_speed}
                          min={0.6}
                          max={1.8}
                          onChange={(v) => void patchCategory("voice", { friday_speed: v })}
                          format={(v) => `${v.toFixed(2)}x`}
                        />
                      </SettingRow>
                      <SettingRow label="FRIDAY Volume">
                        <SliderControl
                          value={currentDraft.voice.friday_volume}
                          min={0}
                          max={1}
                          onChange={(v) => void patchCategory("voice", { friday_volume: v })}
                          format={(v) => `${Math.round(v * 100)}%`}
                        />
                      </SettingRow>

                      <SettingRow label="Audio Output Device" restartRequired>
                        <select
                          value={currentDraft.voice.output_device || ""}
                          onChange={(e) =>
                            void patchCategory("voice", { output_device: e.target.value || null })
                          }
                          className="rounded-xl bg-black/40 border border-white/10 px-2.5 py-1.5 text-xs text-white max-w-[220px]"
                        >
                          <option value="">System Default Output</option>
                          {(settingsRuntime?.output_devices || []).map((d) => (
                            <option key={d.index} value={d.name}>
                              {d.name}
                            </option>
                          ))}
                        </select>
                      </SettingRow>
                      <SettingRow label="Auto-Speak Replies" description="Automatically speak assistant replies aloud.">
                        <ToggleSwitch
                          checked={currentDraft.voice.auto_speak_replies}
                          onChange={(v) => void patchCategory("voice", { auto_speak_replies: v })}
                        />
                      </SettingRow>
                      <SettingRow label="Read Typed Responses Aloud">
                        <ToggleSwitch
                          checked={currentDraft.voice.speak_typed_replies}
                          onChange={(v) => void patchCategory("voice", { speak_typed_replies: v })}
                        />
                      </SettingRow>
                    </SettingCard>
                  </div>
                )}

                {section === "mic" && (
                  <div className="space-y-4">
                    <SectionHeader
                      title="Microphone & Wake Words"
                      description="Audio input device, VAD sensitivity, noise suppression, wake word standby, and speaker verification."
                      onResetCategory={() => void handleResetCategory("mic")}
                    />
                    <SettingCard>
                      <SettingRow
                        label="Microphone Access"
                        description={
                          settingsRuntime?.detailed_permissions?.microphone?.granted === false
                            ? settingsRuntime?.detailed_permissions?.microphone?.reason ||
                              "Grant microphone permission in system privacy settings."
                            : `Ready${settingsRuntime?.detailed_permissions?.microphone?.backend ? ` (${String(settingsRuntime.detailed_permissions.microphone.backend).toUpperCase()})` : ""}`
                        }
                      >
                        <span
                          className={`rounded-full px-2.5 py-1 text-[11px] font-medium ${
                            settingsRuntime?.detailed_permissions?.microphone?.granted === false
                              ? "bg-amber-500/20 text-amber-200 border border-amber-400/30"
                              : "bg-emerald-500/15 text-emerald-200 border border-emerald-400/25"
                          }`}
                        >
                          {settingsRuntime?.detailed_permissions?.microphone?.granted === false
                            ? "Permission Needed"
                            : "Granted"}
                        </span>
                      </SettingRow>
                      <SettingRow label="Microphone Input Device" restartRequired>
                        <div className="flex items-center gap-2">
                          <select
                            value={currentDraft.mic.input_device || ""}
                            onChange={(e) =>
                              void patchCategory("mic", { input_device: e.target.value || null })
                            }
                            className="rounded-xl bg-black/40 border border-white/10 px-2.5 py-1.5 text-xs text-white max-w-[200px]"
                          >
                            <option value="">System Default Microphone</option>
                            {(settingsRuntime?.input_devices || []).map((d) => (
                              <option key={d.index} value={d.name}>
                                {d.name}{d.host_api ? ` (${d.host_api})` : ""}
                              </option>
                            ))}
                          </select>
                          <button
                            type="button"
                            onClick={() => {
                              if (micTesting) {
                                micTestCancelledRef.current = true;
                                setMicTesting(false);
                                setMicTestLevel(0);
                                setMicTestStatus("Stopped");
                                return;
                              }
                              micTestCancelledRef.current = false;
                              setMicTesting(true);
                              setMicTestStatus("Listening briefly...");
                              void backendClient
                                .testMicrophone({
                                  input_device: currentDraft.mic.input_device || null,
                                  duration_seconds: 0.65,
                                })
                                .then((res) => {
                                  if (micTestCancelledRef.current) return;
                                  setMicTestLevel(Math.max(0, Math.min(1, Number(res.level || 0))));
                                  setMicTestStatus(
                                    res.ok
                                      ? res.speech_detected
                                        ? `Signal detected (${res.device_name})`
                                        : `Ready — quiet (${res.device_name})`
                                      : res.error || "Microphone unavailable"
                                  );
                                })
                                .catch((err) => {
                                  if (!micTestCancelledRef.current) {
                                    setMicTestStatus(String(err));
                                  }
                                })
                                .finally(() => {
                                  if (!micTestCancelledRef.current) {
                                    setMicTesting(false);
                                  }
                                });
                            }}
                            className="rounded-xl border border-white/10 bg-white/5 hover:bg-white/10 px-2.5 py-1.5 text-[11px] text-white/85 whitespace-nowrap"
                          >
                            {micTesting ? "Testing..." : "Test Mic"}
                          </button>
                        </div>
                      </SettingRow>
                      {(micTesting || micTestStatus) && (
                        <div className="px-4 py-2 border-t border-white/5 flex items-center justify-between gap-3">
                          <div className="flex-1 h-1.5 rounded-full bg-white/10 overflow-hidden">
                            <div
                              className="h-full bg-sky-400 transition-all duration-150"
                              style={{ width: `${Math.round(micTestLevel * 100)}%` }}
                            />
                          </div>
                          <span className="text-[11px] text-white/60 truncate max-w-[260px]">
                            {micTestStatus}
                          </span>
                        </div>
                      )}
                      <SettingRow
                        label="Auto-Fallback Audio Device"
                        description="Allow switching to system default if your selected microphone or headset disconnects."
                      >
                        <ToggleSwitch
                          checked={Boolean(currentDraft.mic.auto_fallback_device)}
                          onChange={(v) => void patchCategory("mic", { auto_fallback_device: v })}
                        />
                      </SettingRow>
                      <SettingRow label="Voice Activity Sensitivity (VAD)" description="Lower values detect softer speech; higher values reject ambient chatter.">
                        <SliderControl
                          value={currentDraft.mic.vad_threshold}
                          min={0.1}
                          max={0.95}
                          onChange={(v) => void patchCategory("mic", { vad_threshold: v })}
                          format={(v) => v.toFixed(2)}
                        />
                      </SettingRow>
                      <SettingRow label="Wake Word Standby (&quot;Hey Jarvis&quot; / &quot;Hey Friday&quot;)" description="Sherpa-ONNX wake phrases are fixed to Hey Jarvis &amp; Hey Friday.">
                        <ToggleSwitch
                          checked={currentDraft.mic.wake_word_enabled}
                          onChange={(v) => void patchCategory("mic", { wake_word_enabled: v })}
                        />
                      </SettingRow>
                      <SettingRow label="Wake Word Threshold">
                        <SliderControl
                          value={currentDraft.mic.kws_threshold}
                          min={0.02}
                          max={0.6}
                          step={0.02}
                          onChange={(v) => void patchCategory("mic", { kws_threshold: v })}
                          format={(v) => v.toFixed(2)}
                        />
                      </SettingRow>
                      <SettingRow label="Background Noise Suppression">
                        <ToggleSwitch
                          checked={currentDraft.mic.noise_suppression}
                          onChange={(v) => void patchCategory("mic", { noise_suppression: v })}
                        />
                      </SettingRow>
                      <SettingRow label="Acoustic Echo Cancellation">
                        <ToggleSwitch
                          checked={currentDraft.mic.echo_cancellation}
                          onChange={(v) => void patchCategory("mic", { echo_cancellation: v })}
                        />
                      </SettingRow>
                      <SettingRow
                        label="Shift-Key Press to Interrupt"
                        description="Press Shift while the assistant is speaking to stop immediately and listen for your next command."
                      >
                        <ToggleSwitch
                          checked={currentDraft.mic.shift_interrupt_enabled ?? true}
                          onChange={(v) => void patchCategory("mic", { shift_interrupt_enabled: v })}
                        />
                      </SettingRow>
                      <SettingRow label="Owner-Only Speaker Verification" description="Reject unrecognized background voices before execution.">
                        <ToggleSwitch
                          checked={currentDraft.mic.owner_only_mode}
                          onChange={(v) => void patchCategory("mic", { owner_only_mode: v })}
                        />
                      </SettingRow>
                    </SettingCard>
                  </div>
                )}

                {section === "floating" && (
                  <div className="space-y-4">
                    <SectionHeader
                      title="Floating Assistant"
                      description="Synchronized immediately with the transparent floating desktop orb and Quick Chat."
                      onResetCategory={() => void handleResetCategory("floating")}
                    />
                    <SettingCard>
                      <SettingRow label="Enable Floating Assistant">
                        <ToggleSwitch
                          checked={currentDraft.floating.enabled}
                          onChange={(v) => {
                            if (isTauriEnv()) {
                              void invoke("set_floating_enabled", { enabled: v }).catch(() => {});
                            }
                            void patchCategory("floating", { enabled: v });
                          }}
                        />
                      </SettingRow>
                      <SettingRow label="Orb Size">
                        <select
                          value={floatingPrefs.orbSize}
                          onChange={(e) => {
                            const sz = e.target.value as OrbSizePreset;
                            updateFloatingPrefs({ orbSize: sz });
                            void patchCategory("floating", { orb_size: sz });
                          }}
                          className="rounded-xl bg-black/40 border border-white/10 px-2.5 py-1.5 text-xs text-white"
                        >
                          <option value="small">Small (64px)</option>
                          <option value="medium">Medium (96px)</option>
                          <option value="large">Large (128px)</option>
                          <option value="xlarge">Extra Large (160px)</option>
                        </select>
                      </SettingRow>
                      <SettingRow label="Orb Opacity">
                        <SliderControl
                          value={floatingPrefs.idleOpacity}
                          min={0.45}
                          max={1}
                          onChange={(v) => {
                            updateFloatingPrefs({ idleOpacity: v });
                            void patchCategory("floating", { orb_opacity: v });
                          }}
                          format={(v) => `${Math.round(v * 100)}%`}
                        />
                      </SettingRow>
                      <SettingRow label="Always on Top">
                        <ToggleSwitch
                          checked={floatingPrefs.alwaysOnTop}
                          onChange={(v) => {
                            updateFloatingPrefs({ alwaysOnTop: v });
                            void patchCategory("floating", { always_on_top: v });
                          }}
                        />
                      </SettingRow>
                      <SettingRow label="Lock Position">
                        <ToggleSwitch
                          checked={floatingPrefs.positionLocked}
                          onChange={(v) => {
                            updateFloatingPrefs({ positionLocked: v });
                            void patchCategory("floating", { position_locked: v });
                          }}
                        />
                      </SettingRow>
                      <SettingRow label="Magnetic Screen-Edge Snapping">
                        <ToggleSwitch
                          checked={floatingPrefs.edgeSnap}
                          onChange={(v) => {
                            updateFloatingPrefs({ edgeSnap: v });
                            void patchCategory("floating", { edge_snap: v });
                          }}
                        />
                      </SettingRow>
                      <SettingRow label="Exclude from Screen Captures">
                        <ToggleSwitch
                          checked={floatingPrefs.excludeFromCapture}
                          onChange={(v) => {
                            updateFloatingPrefs({ excludeFromCapture: v });
                            void patchCategory("floating", { exclude_from_capture: v });
                          }}
                        />
                      </SettingRow>
                      <SettingRow label="Response Bubbles">
                        <ToggleSwitch
                          checked={floatingPrefs.responseBubblesEnabled}
                          onChange={(v) => {
                            updateFloatingPrefs({ responseBubblesEnabled: v });
                            void patchCategory("floating", { response_bubbles_enabled: v });
                          }}
                        />
                      </SettingRow>
                      <SettingRow label="Reset Floating Orb Position">
                        <button
                          type="button"
                          onClick={() => {
                            updateFloatingPrefs({ savedPosition: null });
                            setNotice("Floating orb position reset to bottom-right.");
                          }}
                          className="px-3 py-1.5 rounded-xl text-xs bg-white/10 hover:bg-white/16 border border-white/15 text-white cursor-pointer"
                        >
                          Reset Position
                        </button>
                      </SettingRow>
                    </SettingCard>
                  </div>
                )}

                {section === "chat" && (
                  <div className="space-y-4">
                    <SectionHeader
                      title="Chat & Conversations"
                      description="Typography, spacing, markdown rendering, code blocks, and conversation composer behavior."
                      onResetCategory={() => void handleResetCategory("chat")}
                    />
                    <SettingCard>
                      <SettingRow label="Default Interface Mode">
                        <select
                          value={currentDraft.chat.default_mode}
                          onChange={(e) => {
                            const mode = e.target.value as "immersive" | "chat";
                            useAssistantStore.getState().setInterfaceMode(mode);
                            void patchCategory("chat", { default_mode: mode });
                          }}
                          className="rounded-xl bg-black/40 border border-white/10 px-2.5 py-1.5 text-xs text-white"
                        >
                          <option value="immersive">Immersive Orb Mode</option>
                          <option value="chat">Expanded Chat Mode</option>
                        </select>
                      </SettingRow>
                      <SettingRow label="Chat Font Size">
                        <select
                          value={currentDraft.chat.font_size}
                          onChange={(e) => void patchCategory("chat", { font_size: e.target.value })}
                          className="rounded-xl bg-black/40 border border-white/10 px-2.5 py-1.5 text-xs text-white"
                        >
                          <option value="sm">Compact</option>
                          <option value="md">Standard</option>
                          <option value="lg">Comfortable Large</option>
                        </select>
                      </SettingRow>
                      <SettingRow label="Message Spacing">
                        <select
                          value={currentDraft.chat.message_spacing}
                          onChange={(e) => void patchCategory("chat", { message_spacing: e.target.value })}
                          className="rounded-xl bg-black/40 border border-white/10 px-2.5 py-1.5 text-xs text-white"
                        >
                          <option value="compact">Compact</option>
                          <option value="comfortable">Comfortable</option>
                          <option value="spacious">Spacious</option>
                        </select>
                      </SettingRow>
                      <SettingRow label="Show Message Timestamps">
                        <ToggleSwitch
                          checked={currentDraft.chat.show_timestamps}
                          onChange={(v) => void patchCategory("chat", { show_timestamps: v })}
                        />
                      </SettingRow>
                      <SettingRow label="Auto-Scroll on New Messages">
                        <ToggleSwitch
                          checked={currentDraft.chat.auto_scroll}
                          onChange={(v) => void patchCategory("chat", { auto_scroll: v })}
                        />
                      </SettingRow>
                      <SettingRow label="Enter to Send Message" description="When off, use ⌘Enter / button to send.">
                        <ToggleSwitch
                          checked={currentDraft.chat.enter_to_send}
                          onChange={(v) => void patchCategory("chat", { enter_to_send: v })}
                        />
                      </SettingRow>
                      <SettingRow label="Wrap Long Code Lines by Default">
                        <ToggleSwitch
                          checked={currentDraft.chat.code_line_wrap}
                          onChange={(v) => void patchCategory("chat", { code_line_wrap: v })}
                        />
                      </SettingRow>
                    </SettingCard>
                  </div>
                )}

                {section === "privacy" && (
                  <div className="space-y-4">
                    <div className="flex items-start justify-between gap-3">
                      <SectionHeader
                        title="Privacy & Permissions"
                        description="Manage JARVIS feature permissions, scoped folder access, memory privacy, and OS consent."
                        onResetCategory={() => void handleResetCategory("privacy")}
                      />
                      <button
                        type="button"
                        onClick={() => {
                          void backendClient
                            .getPermissionsStatus(true)
                            .then((res) => {
                              setPermRecords(res.permissions);
                              setAuthFolders(res.authorized_folders);
                            })
                            .catch(() => {});
                        }}
                        className="rounded-xl border border-white/10 bg-white/5 hover:bg-white/10 px-3 py-1.5 text-xs text-white/85 whitespace-nowrap cursor-pointer"
                      >
                        Refresh Status
                      </button>
                    </div>
                    <SettingCard>
                      <SettingRow label="Enable Permanent Memory" description="Share remembered facts across J.A.R.V.I.S. and FRIDAY locally.">
                        <ToggleSwitch
                          checked={currentDraft.privacy.memory_enabled}
                          onChange={(v) => void patchCategory("privacy", { memory_enabled: v })}
                        />
                      </SettingRow>
                      <SettingRow label="Automatic Fact Extraction">
                        <ToggleSwitch
                          checked={currentDraft.privacy.memory_auto_extract}
                          onChange={(v) => void patchCategory("privacy", { memory_auto_extract: v })}
                        />
                      </SettingRow>
                      <SettingRow label="Autonomous Agent Mode" description="Critical action confirmations always remain enforced.">
                        <select
                          value={currentDraft.privacy.autonomy_mode}
                          onChange={(e) => void patchCategory("privacy", { autonomy_mode: e.target.value })}
                          className="rounded-xl bg-black/40 border border-white/10 px-2.5 py-1.5 text-xs text-white"
                        >
                          <option value="assisted">Assisted (Approve plan before execution)</option>
                          <option value="intelligent">Intelligent (Safe steps auto; approve risky)</option>
                          <option value="autonomous">Autonomous (Full execution within limits)</option>
                        </select>
                      </SettingRow>
                      <SettingRow
                        label="Critical Action Approvals"
                        description="Deletion, file overwrite, system shutdown/restart, and sensitive operations always require explicit confirmation."
                      >
                        <span className="rounded-full bg-emerald-500/15 border border-emerald-400/25 px-2.5 py-1 text-[11px] text-emerald-200">
                          Always Active
                        </span>
                      </SettingRow>
                    </SettingCard>

                    <SettingCard>
                      {(permRecords || settingsRuntime?.permission_records || []).map((rec) => {
                        const statusMap: Record<string, { label: string; cls: string }> = {
                          granted: { label: "Granted", cls: "text-emerald-300" },
                          disabled_by_user: { label: "Disabled", cls: "text-neutral-400" },
                          denied: { label: "Denied", cls: "text-rose-300" },
                          restricted_by_os: { label: "Restricted", cls: "text-rose-300" },
                          requires_system_settings: { label: "Permission required", cls: "text-amber-300" },
                          not_requested: { label: "Permission required", cls: "text-amber-300" },
                          temporarily_unavailable: { label: "Unavailable", cls: "text-amber-300" },
                          unsupported: { label: "Unsupported", cls: "text-neutral-400" },
                          unknown: { label: "System Controlled", cls: "text-amber-300" },
                        };
                        const stInfo = statusMap[rec.effective_status] || { label: rec.effective_status, cls: "text-neutral-300" };
                        return (
                          <SettingRow key={rec.permission_id} label={rec.label} description={rec.description}>
                            <div className="flex items-center gap-2">
                              <span className={`text-xs font-medium ${stInfo.cls}`}>{stInfo.label}</span>
                              {rec.preference_key && rec.os_status !== "denied" && rec.os_status !== "unsupported" && (
                                <ToggleSwitch
                                  checked={Boolean(rec.user_preference)}
                                  onChange={(v) => {
                                    void backendClient
                                      .setFeaturePermission(rec.preference_key!, v)
                                      .then((res) => {
                                        if (res.permissions) setPermRecords(res.permissions);
                                      })
                                      .catch(() => {});
                                  }}
                                />
                              )}
                              {rec.settings_url && (
                                <button
                                  type="button"
                                  onClick={() => {
                                    if (isTauriEnv()) {
                                      const cmd =
                                        settingsRuntime?.platform?.system === "Darwin"
                                          ? "open_macos_privacy_pane"
                                          : "open_system_privacy_pane";
                                      void invoke(cmd, { pane: rec.permission_id }).catch(() => {
                                        void backendClient.openPermissionSystemSettings(rec.permission_id);
                                      });
                                    } else {
                                      void backendClient.openPermissionSystemSettings(rec.permission_id);
                                    }
                                  }}
                                  className="px-2.5 py-1 rounded-lg text-[11px] bg-white/10 hover:bg-white/16 border border-white/15 text-neutral-200 cursor-pointer whitespace-nowrap"
                                >
                                  Open System Settings
                                </button>
                              )}
                            </div>
                          </SettingRow>
                        );
                      })}
                    </SettingCard>

                    <SettingCard>
                      <SettingRow
                        label="Authorized Folders"
                        description="Restrict file tools to approved folders (`Read Only` blocks modification or deletion inside that folder)."
                      >
                        <div className="flex items-center gap-1.5">
                          <input
                            type="text"
                            value={newFolderPath}
                            onChange={(e) => setNewFolderPath(e.target.value)}
                            placeholder="~/Documents/Projects"
                            className="rounded-lg bg-black/40 border border-white/10 px-2 py-1 text-xs text-white w-36"
                          />
                          <select
                            value={newFolderAccess}
                            onChange={(e) => setNewFolderAccess(e.target.value as "read_only" | "read_write")}
                            className="rounded-lg bg-black/40 border border-white/10 px-1.5 py-1 text-[11px] text-white"
                          >
                            <option value="read_only">Read Only</option>
                            <option value="read_write">Read & Write</option>
                          </select>
                          <button
                            type="button"
                            onClick={() => {
                              if (!newFolderPath.trim()) return;
                              void backendClient
                                .addAuthorizedFolder(newFolderPath.trim(), newFolderAccess)
                                .then((res) => {
                                  setAuthFolders(res.folders);
                                  setNewFolderPath("");
                                })
                                .catch((e) => setError(String(e)));
                            }}
                            className="rounded-lg border border-white/15 bg-white/10 hover:bg-white/15 px-2.5 py-1 text-[11px] text-white cursor-pointer"
                          >
                            Add
                          </button>
                        </div>
                      </SettingRow>
                      {(authFolders || settingsRuntime?.authorized_folders || []).map((f) => (
                        <SettingRow
                          key={f.path}
                          label={f.label}
                          description={`${f.path} · ${f.access === "read_only" ? "Read Only" : "Read & Write"}`}
                        >
                          <button
                            type="button"
                            onClick={() => {
                              void backendClient
                                .removeAuthorizedFolder(f.path)
                                .then((res) => setAuthFolders(res.folders))
                                .catch(() => {});
                            }}
                            className="px-2 py-1 rounded-lg text-[11px] bg-white/5 hover:bg-rose-500/20 border border-white/10 text-neutral-300 cursor-pointer"
                          >
                            Remove
                          </button>
                        </SettingRow>
                      ))}
                    </SettingCard>

                    <SettingCard>
                      <SettingRow
                        label="Native macOS Notifications"
                        description="Show native alerts for completed tasks, failures, permission requests, disconnections, and finished timers."
                      >
                        <ToggleSwitch
                          checked={currentDraft.notifications?.enabled ?? true}
                          onChange={(v) => void patchCategory("notifications", { enabled: v })}
                        />
                      </SettingRow>
                      {(currentDraft.notifications?.enabled ?? true) && (
                        <>
                          {(
                            [
                              ["timer_completed", "Timer & Alarm Completed"],
                              ["task_completed", "Task Completed"],
                              ["task_failed", "Task Failed"],
                              ["permission_required", "Permission / Approval Required"],
                              ["backend_disconnected", "Backend Disconnected"],
                            ] as const
                          ).map(([key, label]) => (
                            <SettingRow key={key} label={label}>
                              <ToggleSwitch
                                checked={currentDraft.notifications?.[key] ?? true}
                                onChange={(v) => void patchCategory("notifications", { [key]: v })}
                              />
                            </SettingRow>
                          ))}
                        </>
                      )}
                    </SettingCard>

                    <div className="flex flex-wrap gap-2">
                      {(
                        [
                          ["memory", "Open Memory Dashboard", Brain],
                          ["vision", "Open Computer Vision", Eye],
                          ["tasks", "Open Live Activity", Activity],
                        ] as const
                      ).map(([tab, label, Icon]) => (
                        <button
                          key={tab}
                          type="button"
                          onClick={() => {
                            setSettingsOpen(false);
                            setActiveDashboard(tab);
                          }}
                          className="inline-flex items-center gap-1.5 px-3 py-2 rounded-xl text-xs bg-white/[0.06] hover:bg-white/[0.12] border border-white/10 text-neutral-200 cursor-pointer"
                        >
                          <Icon size={13} />
                          {label}
                        </button>
                      ))}
                    </div>
                  </div>
                )}

                {section === "browser" && (
                  <div className="space-y-4">
                    <SectionHeader
                      title="Browser & Privacy"
                      description="Unified controls for Personal Chrome, Managed Browser, Web Search, Research, Downloads, Privacy & Service Health."
                      onResetCategory={() => void handleResetCategory("browser")}
                    />

                    {/* A. General Browser Settings */}
                    <SettingCard title="General Browser Settings">
                      <SettingRow
                        label="Preferred Browser Source"
                        description="Default browser when commands do not explicitly name Chrome or Managed Browser."
                      >
                        <select
                          value={currentDraft.browser?.preferred_browser_source ?? "auto"}
                          onChange={(e) =>
                            void patchCategory("browser", { preferred_browser_source: e.target.value })
                          }
                          className="rounded-xl bg-black/40 border border-white/10 px-2.5 py-1.5 text-xs text-white"
                        >
                          <option value="auto">Automatic (Active / Permitted)</option>
                          <option value="personal_chrome">Personal Google Chrome</option>
                          <option value="managed">Managed Playwright Browser</option>
                        </select>
                      </SettingRow>
                      <SettingRow
                        label="Enable Managed Playwright Browser"
                        description="Isolated browser with camera, mic, geolocation, notifications & popups denied by default."
                      >
                        <ToggleSwitch
                          checked={currentDraft.browser?.managed_browser_enabled ?? true}
                          onChange={(v) => void patchCategory("browser", { managed_browser_enabled: v })}
                        />
                      </SettingRow>
                      <SettingRow
                        label="HTTP-Only Webpage Reading"
                        description="Skip headless Playwright hydration fallback when extracting public webpages."
                      >
                        <ToggleSwitch
                          checked={currentDraft.browser?.http_only_webpage_reading ?? false}
                          onChange={(v) => void patchCategory("browser", { http_only_webpage_reading: v })}
                        />
                      </SettingRow>
                      <SettingRow
                        label="Personal Chrome for YouTube"
                        description="Independently control YouTube search & playback in your signed-in Google Chrome."
                      >
                        <ToggleSwitch
                          checked={currentDraft.general.personal_chrome_youtube ?? true}
                          onChange={(v) => void patchCategory("general", { personal_chrome_youtube: v })}
                        />
                      </SettingRow>
                      <SettingRow
                        label="Allow Selected Multi-Tab Comparisons"
                        description="Compare 2–4 explicitly selected tabs side by side in Markdown."
                      >
                        <ToggleSwitch
                          checked={currentDraft.browser?.allow_multi_tab_comparison ?? true}
                          onChange={(v) => void patchCategory("browser", { allow_multi_tab_comparison: v })}
                        />
                      </SettingRow>
                      <SettingRow label="Maximum Comparison Tabs (2–4)">
                        <select
                          value={currentDraft.browser?.max_comparison_tabs ?? 4}
                          onChange={(e) =>
                            void patchCategory("browser", { max_comparison_tabs: Number(e.target.value) || 4 })
                          }
                          className="rounded-xl bg-black/40 border border-white/10 px-2.5 py-1.5 text-xs text-white"
                        >
                          <option value={2}>2 Tabs</option>
                          <option value={3}>3 Tabs</option>
                          <option value={4}>4 Tabs (Max)</option>
                        </select>
                      </SettingRow>
                      <SettingRow
                        label="Idle Browser Release Timeout"
                        description="Release idle JARVIS-owned Playwright instances to preserve 16 GB RAM."
                      >
                        <select
                          value={currentDraft.browser?.idle_browser_cleanup_seconds ?? 300}
                          onChange={(e) =>
                            void patchCategory("browser", { idle_browser_cleanup_seconds: Number(e.target.value) || 300 })
                          }
                          className="rounded-xl bg-black/40 border border-white/10 px-2.5 py-1.5 text-xs text-white"
                        >
                          <option value={120}>2 Minutes</option>
                          <option value={300}>5 Minutes</option>
                          <option value={900}>15 Minutes</option>
                          <option value={1800}>30 Minutes</option>
                        </select>
                      </SettingRow>
                    </SettingCard>

                    {/* B. Web Search & Research */}
                    <SettingCard title="Web Search & Research">
                      <SettingRow
                        label="Enable Live Web Search"
                        description="Allow search queries and automated multi-step web research."
                      >
                        <ToggleSwitch
                          checked={currentDraft.browser?.web_search_enabled ?? true}
                          onChange={(v) => void patchCategory("browser", { web_search_enabled: v })}
                        />
                      </SettingRow>
                      <SettingRow label="Preferred Search Provider">
                        <select
                          value={currentDraft.browser?.preferred_search_provider ?? "auto"}
                          onChange={(e) =>
                            void patchCategory("browser", { preferred_search_provider: e.target.value })
                          }
                          className="rounded-xl bg-black/40 border border-white/10 px-2.5 py-1.5 text-xs text-white"
                        >
                          <option value="auto">Automatic (Recommended)</option>
                          <option value="duckduckgo_lite">DuckDuckGo Lite</option>
                          <option value="duckduckgo_html">DuckDuckGo HTML</option>
                          <option value="bing_rss">Bing Search RSS</option>
                          <option value="bing_news_rss">Bing News RSS</option>
                          <option value="wikipedia">Wikipedia</option>
                          <option value="playwright_ddg">Managed Browser Search</option>
                        </select>
                      </SettingRow>
                      <SettingRow label="Default Research Mode">
                        <select
                          value={currentDraft.browser?.default_research_mode ?? "standard"}
                          onChange={(e) =>
                            void patchCategory("browser", { default_research_mode: e.target.value })
                          }
                          className="rounded-xl bg-black/40 border border-white/10 px-2.5 py-1.5 text-xs text-white"
                        >
                          <option value="quick">Quick (1 query, up to 2 sources)</option>
                          <option value="standard">Standard (2 queries, up to 3 sources)</option>
                          <option value="detailed">Detailed (3 queries, up to 5 sources)</option>
                        </select>
                      </SettingRow>
                      <SettingRow label="Max Research Sources (2–5)">
                        <select
                          value={currentDraft.browser?.research_max_sources ?? 5}
                          onChange={(e) =>
                            void patchCategory("browser", { research_max_sources: Number(e.target.value) || 5 })
                          }
                          className="rounded-xl bg-black/40 border border-white/10 px-2.5 py-1.5 text-xs text-white"
                        >
                          <option value={2}>2 Sources</option>
                          <option value={3}>3 Sources</option>
                          <option value={4}>4 Sources</option>
                          <option value={5}>5 Sources (Max)</option>
                        </select>
                      </SettingRow>
                      <SettingRow label="Research Reports Directory" description="Folder for saved .md, .txt, and .pdf reports.">
                        <input
                          type="text"
                          value={currentDraft.browser?.research_reports_dir ?? ""}
                          placeholder="~/Documents/JARVIS/Research"
                          onChange={(e) =>
                            void patchCategory("browser", { research_reports_dir: e.target.value })
                          }
                          className="w-52 rounded-xl bg-black/40 border border-white/10 px-2.5 py-1 text-xs text-white placeholder-neutral-500"
                        />
                      </SettingRow>
                      <SettingRow label="Enable Short-Lived Search Cache">
                        <ToggleSwitch
                          checked={currentDraft.browser?.search_cache_enabled ?? true}
                          onChange={(v) => void patchCategory("browser", { search_cache_enabled: v })}
                        />
                      </SettingRow>
                      <SettingRow label="Clear Search & Webpage Caches">
                        <button
                          type="button"
                          onClick={() => {
                            void backendClient.clearWebCaches().then(() => {
                              setNotice("Cleared ephemeral search & webpage caches.");
                              window.setTimeout(() => setNotice(null), 2400);
                            });
                          }}
                          className="px-3 py-1.5 rounded-xl text-xs bg-white/10 hover:bg-white/16 border border-white/15 text-white cursor-pointer"
                        >
                          Clear Caches
                        </button>
                      </SettingRow>
                    </SettingCard>

                    {/* C. Download Settings */}
                    <SettingCard title="Download Settings">
                      <SettingRow label="Allow Authorized Document Downloads">
                        <ToggleSwitch
                          checked={currentDraft.browser?.downloads_enabled ?? true}
                          onChange={(v) => void patchCategory("browser", { downloads_enabled: v })}
                        />
                      </SettingRow>
                      <SettingRow label="Default Direct Download Folder" description="Blank uses ~/Downloads.">
                        <input
                          type="text"
                          value={currentDraft.browser?.default_download_dir ?? ""}
                          placeholder="~/Downloads"
                          onChange={(e) =>
                            void patchCategory("browser", { default_download_dir: e.target.value })
                          }
                          className="w-52 rounded-xl bg-black/40 border border-white/10 px-2.5 py-1 text-xs text-white placeholder-neutral-500"
                        />
                      </SettingRow>
                      <SettingRow label="Maximum Download Size (MB)">
                        <input
                          type="number"
                          min={5}
                          max={200}
                          value={currentDraft.general.max_download_mb ?? 50}
                          onChange={(e) =>
                            void patchCategory("general", {
                              max_download_mb: Math.max(5, Math.min(200, Number(e.target.value) || 50)),
                            })
                          }
                          className="w-20 rounded-xl bg-black/40 border border-white/10 px-2.5 py-1 text-xs text-white text-right"
                        />
                      </SettingRow>
                      <SettingRow label="Allowed Safe Document Formats" description="Executables & macros remain permanently blocked.">
                        <input
                          type="text"
                          value={(currentDraft.browser?.allowed_download_formats ?? [".pdf", ".docx", ".pptx", ".xlsx", ".csv", ".txt", ".md"]).join(", ")}
                          onChange={(e) =>
                            void patchCategory("browser", {
                              allowed_download_formats: e.target.value.split(",").map((s) => s.trim()).filter(Boolean),
                            })
                          }
                          className="w-52 rounded-xl bg-black/40 border border-white/10 px-2.5 py-1 text-xs text-white"
                        />
                      </SettingRow>
                      <SettingRow label="Clean Temporary Download Artifacts" description="Remove incomplete .jarvis_partial files without touching user files.">
                        <button
                          type="button"
                          onClick={() => {
                            void backendClient.cleanupPartialDownloads().then((res) => {
                              setNotice(`Cleaned ${res.removed} temporary partial file(s).`);
                              window.setTimeout(() => setNotice(null), 2400);
                            });
                          }}
                          className="px-3 py-1.5 rounded-xl text-xs bg-white/10 hover:bg-white/16 border border-white/15 text-white cursor-pointer"
                        >
                          Clean Partial Files
                        </button>
                      </SettingRow>
                    </SettingCard>

                    {/* D. Privacy, Security & Diagnostics */}
                    <SettingCard title="Privacy, Security & Diagnostics">
                      <SettingRow
                        label="Allow Personal Chrome Tab Discovery"
                        description="Opt-in AppleScript metadata only for frontmost normal Chrome window (never incognito, passwords, or cookies)."
                      >
                        <ToggleSwitch
                          checked={currentDraft.browser?.allow_personal_chrome_tabs ?? false}
                          onChange={(v) => void patchCategory("browser", { allow_personal_chrome_tabs: v })}
                        />
                      </SettingRow>
                      <SettingRow
                        label="Allow Active Public Webpage Reading"
                        description="Opt-in permission to fetch public URLs from open Personal Chrome tabs."
                      >
                        <ToggleSwitch
                          checked={currentDraft.browser?.allow_personal_chrome_reading ?? false}
                          onChange={(v) => void patchCategory("browser", { allow_personal_chrome_reading: v })}
                        />
                      </SettingRow>
                      <SettingRow
                        label="Allow Authorized Browser Screen Analysis"
                        description="Opt-in fallback for authenticated pages only when you also approve screen reading."
                      >
                        <ToggleSwitch
                          checked={currentDraft.browser?.allow_browser_screen_analysis ?? false}
                          onChange={(v) => void patchCategory("browser", { allow_browser_screen_analysis: v })}
                        />
                      </SettingRow>
                      <SettingRow
                        label="Restricted Sensitive Domains"
                        description="Comma-separated domains added alongside built-in banking, password manager, healthcare & govt blocks."
                      >
                        <input
                          type="text"
                          value={(currentDraft.browser?.blocked_domains ?? []).join(", ")}
                          placeholder="portal.example.edu, internal.corp"
                          onChange={(e) =>
                            void patchCategory("browser", {
                              blocked_domains: e.target.value.split(",").map((s) => s.trim()).filter(Boolean),
                            })
                          }
                          className="w-52 rounded-xl bg-black/40 border border-white/10 px-2.5 py-1 text-xs text-white placeholder-neutral-500"
                        />
                      </SettingRow>
                      <SettingRow label="Privacy-Safe Browser Diagnostics" description="Logs only operation category, duration & status (zero URLs or content).">
                        <ToggleSwitch
                          checked={currentDraft.browser?.diagnostics_enabled ?? true}
                          onChange={(v) => void patchCategory("browser", { diagnostics_enabled: v })}
                        />
                      </SettingRow>
                      <SettingRow label="Clear Context & Diagnostic Logs">
                        <div className="flex flex-wrap gap-2">
                          <button
                            type="button"
                            onClick={() => {
                              void backendClient.clearTemporaryBrowserContext().then(() => {
                                setNotice("Temporary browser & research context cleared.");
                                window.setTimeout(() => setNotice(null), 2400);
                              });
                            }}
                            className="px-2.5 py-1.5 rounded-xl text-xs bg-white/10 hover:bg-white/16 border border-white/15 text-white cursor-pointer"
                          >
                            Clear Context
                          </button>
                          <button
                            type="button"
                            onClick={() => {
                              void backendClient.clearBrowserDiagnostics().then((res) => {
                                setNotice(`Cleared ${res.removed} diagnostic record(s).`);
                                window.setTimeout(() => setNotice(null), 2400);
                              });
                            }}
                            className="px-2.5 py-1.5 rounded-xl text-xs bg-white/10 hover:bg-white/16 border border-white/15 text-white cursor-pointer"
                          >
                            Clear Diagnostics
                          </button>
                        </div>
                      </SettingRow>
                    </SettingCard>

                    {/* E. Local Service & Compatibility Health */}
                    {settingsRuntime?.services && (
                      <SettingCard title="Local Service & Compatibility Inspector">
                        {Object.entries(settingsRuntime.services).map(([svcKey, svcInfo]) => (
                          <SettingRow key={svcKey} label={svcInfo.label} description={svcInfo.detail}>
                            <div className="flex items-center gap-2">
                              <span className={`text-xs font-medium ${svcInfo.available ? "text-emerald-300" : "text-amber-300"}`}>
                                {svcInfo.available ? "Ready" : "Unavailable"}
                              </span>
                              {svcKey === "ollama" && !svcInfo.available && (
                                <button
                                  type="button"
                                  onClick={() => {
                                    void backendClient.startOllamaIfNeeded().then((r) => {
                                      setNotice(r.detail);
                                      window.setTimeout(() => setNotice(null), 2600);
                                    });
                                  }}
                                  className="px-2 py-1 rounded-lg text-[11px] bg-sky-500/20 border border-sky-400/35 text-sky-200 cursor-pointer"
                                >
                                  Start Ollama
                                </button>
                              )}
                            </div>
                          </SettingRow>
                        ))}
                      </SettingCard>
                    )}
                  </div>
                )}

                {section === "vision" && (
                  <div className="space-y-4">
                    <SectionHeader
                      title="Camera & Vision"
                      description="Default camera, mirror preference, OCR confidence, and transient screenshot handling."
                      onResetCategory={() => void handleResetCategory("vision")}
                    />
                    <SettingCard>
                      <SettingRow
                        label="Camera Access"
                        description={
                          visionPerms?.camera === false
                            ? "Camera permission is currently disabled in OS privacy settings."
                            : `Available (${camerasList.length} camera${camerasList.length === 1 ? "" : "s"} detected without activation)`
                        }
                      >
                        <span
                          className={`rounded-full px-2.5 py-1 text-[11px] font-medium ${
                            visionPerms?.camera === false
                              ? "bg-amber-500/20 text-amber-200 border border-amber-400/30"
                              : "bg-emerald-500/15 text-emerald-200 border border-emerald-400/25"
                          }`}
                        >
                          {visionPerms?.camera === false ? "Permission Needed" : "Ready"}
                        </span>
                      </SettingRow>
                      <SettingRow label="Camera Device">
                        <div className="flex items-center gap-2">
                          <select
                            value={currentDraft.vision.default_camera}
                            onChange={(e) =>
                              void patchCategory("vision", { default_camera: Number(e.target.value) })
                            }
                            className="rounded-xl bg-black/40 border border-white/10 px-2.5 py-1.5 text-xs text-white max-w-[200px]"
                          >
                            {camerasList.length === 0 ? (
                              <option value={0}>Default Camera (0)</option>
                            ) : (
                              camerasList.map((cam) => (
                                <option key={cam.index} value={cam.index}>
                                  {cam.name}
                                </option>
                              ))
                            )}
                          </select>
                          <button
                            type="button"
                            onClick={() => {
                              if (cameraTesting) {
                                setCameraTesting(false);
                                setCameraPreviewUrl(null);
                                setCameraTestNotice("Camera released.");
                                void backendClient.stopVisionCamera().catch(() => {});
                                return;
                              }
                              setCameraTesting(true);
                              setCameraTestNotice("Starting camera...");
                              void backendClient
                                .startVisionCamera(currentDraft.vision.default_camera)
                                .then(() => backendClient.getCameraFrame())
                                .then((frame) => {
                                  setCameraPreviewUrl(frame.preview_data_url);
                                  setCameraTestNotice(`Live single test frame captured (${frame.width}x${frame.height}px).`);
                                  return backendClient.stopVisionCamera();
                                })
                                .then(() => setCameraTesting(false))
                                .catch((err) => {
                                  setCameraTesting(false);
                                  setCameraPreviewUrl(null);
                                  setCameraTestNotice(String(err));
                                  void backendClient.stopVisionCamera().catch(() => {});
                                });
                            }}
                            className="rounded-xl border border-white/10 bg-white/5 hover:bg-white/10 px-2.5 py-1.5 text-[11px] text-white/85 whitespace-nowrap"
                          >
                            {cameraTesting ? "Stop Camera" : "Test Camera"}
                          </button>
                        </div>
                      </SettingRow>
                      {(cameraPreviewUrl || cameraTestNotice) && (
                        <div className="px-4 py-2.5 border-t border-white/5 space-y-2">
                          {cameraPreviewUrl && (
                            <img
                              src={cameraPreviewUrl}
                              alt="Camera test frame"
                              className={`max-h-36 rounded-lg border border-white/10 object-contain ${
                                currentDraft.vision.mirror_preview ? "scale-x-[-1]" : ""
                              }`}
                            />
                          )}
                          {cameraTestNotice && (
                            <p className="text-[11px] text-white/60">{cameraTestNotice}</p>
                          )}
                        </div>
                      )}
                      {(visionInfo?.displays || []).length > 0 && (
                        <SettingRow label="Preferred Display">
                          <select
                            value={currentDraft.vision.default_display ?? 0}
                            onChange={(e) =>
                              void patchCategory("vision", { default_display: Number(e.target.value) })
                            }
                            className="rounded-xl bg-black/40 border border-white/10 px-2.5 py-1.5 text-xs text-white max-w-[220px]"
                          >
                            {(visionInfo?.displays || []).map((d, idx) => (
                              <option key={String(d.display_id ?? idx)} value={idx}>
                                Display {idx + 1} ({String(d.width ?? "?")}×{String(d.height ?? "?")})
                              </option>
                            ))}
                          </select>
                        </SettingRow>
                      )}
                      <SettingRow
                        label="Visual Processing Capabilities"
                        description={`OCR: ${visionInfo?.ocr_capabilities?.active_backend || "local"} · Model: ${visionInfo?.vision_model || "qwen3-vl:4b"}`}
                      >
                        <span className="rounded-full bg-white/10 px-2.5 py-1 text-[11px] text-white/80">
                          {visionInfo?.vision_model_loaded ? "OCR + Vision LLM" : "OCR Active"}
                        </span>
                      </SettingRow>
                      <SettingRow label="Mirror Camera Preview">
                        <ToggleSwitch
                          checked={currentDraft.vision.mirror_preview}
                          onChange={(v) => void patchCategory("vision", { mirror_preview: v })}
                        />
                      </SettingRow>
                      <SettingRow label="Exclude Assistant Overlay from Captures">
                        <ToggleSwitch
                          checked={currentDraft.vision.exclude_overlay_from_captures}
                          onChange={(v) => void patchCategory("vision", { exclude_overlay_from_captures: v })}
                        />
                      </SettingRow>
                      <SettingRow label="OCR Confidence Threshold">
                        <SliderControl
                          value={currentDraft.vision.ocr_threshold}
                          min={0.1}
                          max={0.95}
                          onChange={(v) => void patchCategory("vision", { ocr_threshold: v })}
                          format={(v) => v.toFixed(2)}
                        />
                      </SettingRow>
                      <SettingRow label="Transient Screenshots Only" description="Never archive screen/camera frames to disk automatically.">
                        <ToggleSwitch
                          checked={currentDraft.vision.transient_screenshots_only}
                          onChange={(v) => void patchCategory("vision", { transient_screenshots_only: v })}
                        />
                      </SettingRow>
                    </SettingCard>
                  </div>
                )}

                {section === "shortcuts" && (
                  <div className="space-y-4">
                    <SectionHeader
                      title="Keyboard Shortcuts"
                      description="Click any binding and press a new key combination. Global shortcuts apply system-wide."
                      onResetCategory={() => {
                        void handleResetCategory("shortcuts").then(() => {
                          if (isTauriEnv()) {
                            void invoke("update_global_shortcuts", { bindings: {} }).catch(() => {});
                          }
                        });
                      }}
                    />
                    <SettingCard>
                      {Object.entries(SHORTCUT_LABELS).map(([id, meta]) => {
                        const combo = currentDraft.shortcuts.bindings[id] || "Unassigned";
                        const recording = capturingShortcutId === id;
                        return (
                          <SettingRow
                            key={id}
                            label={meta.label}
                            description={`${meta.scope} shortcut`}
                          >
                            <button
                              type="button"
                              onClick={() => setCapturingShortcutId(recording ? null : id)}
                              className={`px-3 py-1.5 rounded-xl text-xs font-mono border transition-colors cursor-pointer ${
                                recording
                                  ? "bg-sky-500/20 border-sky-400 text-sky-200 animate-pulse"
                                  : "bg-black/35 border-white/10 text-neutral-200 hover:border-white/25"
                              }`}
                            >
                              {recording ? "Press keys (Esc to cancel)..." : formatComboDisplay(combo)}
                            </button>
                          </SettingRow>
                        );
                      })}
                    </SettingCard>
                  </div>
                )}

                {section === "performance" && (
                  <div className="space-y-4">
                    <SectionHeader
                      title="Performance"
                      description={
                        settingsRuntime?.platform?.system === "Darwin"
                          ? "Tune FPS, particle count, and rendering resolution for Apple Silicon (16 GB unified memory)."
                          : "Tune FPS, particle count, and rendering resolution for your system hardware."
                      }
                      onResetCategory={() => void handleResetCategory("performance")}
                    />
                    <div className="flex flex-wrap gap-2">
                      {(
                        [
                          ["maximum", "Maximum Quality", { max_fps: 60, idle_fps: 45, resolution_scale: 1.25, particle_density: 1.25, gpu_heavy_effects: true }],
                          ["balanced", "Balanced", { max_fps: 60, idle_fps: 30, resolution_scale: 1.0, particle_density: 1.0, gpu_heavy_effects: true }],
                          ["battery", "Battery Saver", { max_fps: 35, idle_fps: 15, resolution_scale: 0.75, particle_density: 0.45, gpu_heavy_effects: false }],
                        ] as const
                      ).map(([pid, label, patch]) => (
                        <button
                          key={pid}
                          type="button"
                          onClick={() => void patchCategory("performance", { profile: pid, ...patch })}
                          className={`px-3 py-1.5 rounded-xl text-xs border cursor-pointer ${
                            currentDraft.performance.profile === pid
                              ? "bg-sky-500/15 border-sky-400/45 text-sky-200"
                              : "bg-neutral-900/60 border-neutral-800 text-neutral-300"
                          }`}
                        >
                          {label}
                        </button>
                      ))}
                    </div>
                    <SettingCard>
                      <SettingRow label="Maximum Active FPS">
                        <SliderControl
                          value={currentDraft.performance.max_fps}
                          min={20}
                          max={120}
                          step={5}
                          onChange={(v) => void patchCategory("performance", { max_fps: Math.round(v), profile: "custom" })}
                          format={(v) => `${Math.round(v)}`}
                        />
                      </SettingRow>
                      <SettingRow label="Idle FPS">
                        <SliderControl
                          value={currentDraft.performance.idle_fps}
                          min={10}
                          max={60}
                          step={5}
                          onChange={(v) => void patchCategory("performance", { idle_fps: Math.round(v), profile: "custom" })}
                          format={(v) => `${Math.round(v)}`}
                        />
                      </SettingRow>
                      <SettingRow label="Particle Density Multiplier">
                        <SliderControl
                          value={currentDraft.performance.particle_density}
                          min={0}
                          max={1.5}
                          onChange={(v) => void patchCategory("performance", { particle_density: v, profile: "custom" })}
                          format={(v) => `${Math.round(v * 100)}%`}
                        />
                      </SettingRow>
                      <SettingRow label="Pause Rendering When Window Hidden">
                        <ToggleSwitch
                          checked={currentDraft.performance.pause_when_hidden}
                          onChange={(v) => void patchCategory("performance", { pause_when_hidden: v })}
                        />
                      </SettingRow>
                    </SettingCard>
                  </div>
                )}

                {section === "system" && (
                  <div className="space-y-4">
                    {(() => {
                      const hw = hwProfile || settingsRuntime?.hardware_intelligence || null;
                      const primaryGpu = hw?.gpus?.[0];
                      const accelVerified = (hw?.accelerations || [])
                        .filter((a) => a.verified_available && a.backend !== "cpu" && a.backend !== "onnx_cpu")
                        .map((a) => a.backend.replace("apple_metal", "Metal").replace("nvidia_cuda", "CUDA").replace("directml", "DirectML").replace("amd_rocm", "ROCm"));
                      const asrRt = (hw?.runtimes || []).find((r) => r.category === "asr");
                      const visRt = (hw?.runtimes || []).find((r) => r.category === "vision");
                      const ttsReady = (hw?.runtimes || []).some((r) => r.category === "tts" && r.ready);
                      return (
                        <>
                          <div className="flex items-start justify-between gap-3">
                            <SectionHeader
                              title="Hardware Intelligence"
                              description="Read-only local system, memory, graphics, and AI runtime summary."
                            />
                            <button
                              type="button"
                              disabled={hwRefreshing}
                              onClick={() => {
                                setHwRefreshing(true);
                                void backendClient
                                  .getHardwareIntelligence(true)
                                  .then((res) => {
                                    if (res.hardware_intelligence) setHwProfile(res.hardware_intelligence);
                                  })
                                  .catch(() => {})
                                  .finally(() => setHwRefreshing(false));
                              }}
                              className="rounded-xl border border-white/10 bg-white/5 hover:bg-white/10 px-3 py-1.5 text-xs text-white/85 whitespace-nowrap cursor-pointer disabled:opacity-50"
                            >
                              {hwRefreshing ? "Refreshing..." : "Refresh"}
                            </button>
                          </div>
                          <SettingCard>
                            <SettingRow label="Operating System">
                              <span className="text-xs text-neutral-200">
                                {hw ? `${hw.os_info.os_name} ${hw.os_info.os_version}` : "Detecting..."}
                              </span>
                            </SettingRow>
                            <SettingRow label="Processor">
                              <span className="text-xs text-neutral-200">
                                {hw
                                  ? `${hw.processor.model} (${hw.processor.architecture}${hw.processor.physical_cores ? `, ${hw.processor.physical_cores}C/${hw.processor.logical_cores}T` : ""})`
                                  : "Unavailable"}
                              </span>
                            </SettingRow>
                            <SettingRow label="Memory">
                              <span className="text-xs text-neutral-200">
                                {hw && hw.memory.total_physical_gb != null
                                  ? `${hw.memory.total_physical_gb} GB${hw.memory.unified_memory ? " unified memory" : " RAM"} · ${hw.memory.available_physical_gb ?? "?"} GB available`
                                  : "Unavailable"}
                              </span>
                            </SettingRow>
                            <SettingRow label="Graphics Processor">
                              <span className="text-xs text-neutral-200">
                                {primaryGpu
                                  ? primaryGpu.unified_memory
                                    ? `${primaryGpu.name} (unified)`
                                    : primaryGpu.dedicated_vram_gb != null
                                      ? `${primaryGpu.name} (${primaryGpu.dedicated_vram_gb} GB VRAM)`
                                      : primaryGpu.name
                                  : "CPU-only / Unavailable"}
                              </span>
                            </SettingRow>
                            <SettingRow label="AI Acceleration">
                              <span className="text-xs text-neutral-200">
                                {accelVerified.length > 0 ? `${accelVerified.join(", ")} available` : "CPU execution"}
                              </span>
                            </SettingRow>
                            <SettingRow label="Available Storage">
                              <span className="text-xs text-neutral-200">
                                {hw?.storage?.primary_available_gb != null
                                  ? `${hw.storage.primary_available_gb} GB free of ${hw.storage.primary_total_gb ?? "?"} GB`
                                  : "Unavailable"}
                              </span>
                            </SettingRow>
                            <SettingRow label="Local AI Service">
                              <span className="text-xs text-neutral-200">
                                {hw?.ollama_status?.reachable
                                  ? `Local AI service running (${hw.ollama_status.installed_models.length} installed)`
                                  : "Local AI service stopped"}
                              </span>
                            </SettingRow>
                            <SettingRow label="Voice & Vision Runtimes">
                              <span className="text-xs text-neutral-200">
                                {`Speech ${asrRt?.ready ? "available" : "unavailable"} · TTS ${ttsReady ? "ready" : "unavailable"} · Vision ${visRt?.ready ? "ready" : "OCR only"}`}
                              </span>
                            </SettingRow>
                          </SettingCard>
                        </>
                      );
                    })()}
                  </div>
                )}

                {section === "developer" && (
                  <div className="space-y-4">
                    <SectionHeader
                      title="Developer & Diagnostics"
                      description="Sanitized runtime diagnostics and logging controls (never exposes tokens or personal data)."
                      onResetCategory={() => void handleResetCategory("developer")}
                    />
                    <SettingCard>
                      <SettingRow label="Show Advanced Developer Controls">
                        <ToggleSwitch checked={showDevOptions} onChange={setShowDevOptions} />
                      </SettingRow>
                      {showDevOptions && (
                        <>
                          <SettingRow label="Backend Bridge">
                            <span className="text-xs text-neutral-300">
                              {backendConnected ? "Connected" : "Disconnected"}
                            </span>
                          </SettingRow>
                          <SettingRow label="Active Personality / Model">
                            <span className="text-xs text-neutral-300">
                              {personality.assistant_name} · {ollama.model}
                            </span>
                          </SettingRow>
                          <SettingRow label="Log Level" restartRequired>
                            <select
                              value={currentDraft.developer.log_level}
                              onChange={(e) => void patchCategory("developer", { log_level: e.target.value })}
                              className="rounded-xl bg-black/40 border border-white/10 px-2.5 py-1.5 text-xs text-white"
                            >
                              <option value="DEBUG">DEBUG</option>
                              <option value="INFO">INFO</option>
                              <option value="WARNING">WARNING</option>
                              <option value="ERROR">ERROR</option>
                            </select>
                          </SettingRow>
                          <SettingRow label="Sanitized Diagnostic Snapshot">
                            <button
                              type="button"
                              onClick={async () => {
                                const diag = await backendClient.getDiagnostics();
                                await navigator.clipboard.writeText(JSON.stringify(diag, null, 2));
                                setNotice("Sanitized diagnostics copied to clipboard.");
                              }}
                              className="inline-flex items-center gap-1.5 px-3 py-1.5 rounded-xl text-xs bg-white/10 hover:bg-white/16 border border-white/15 text-white cursor-pointer"
                            >
                              <Copy size={12} />
                              Copy Diagnostics
                            </button>
                          </SettingRow>
                          {isTauriEnv() && (
                            <SettingRow
                              label="Owned Python Backend"
                              description="Gracefully restart only JARVIS's owned backend sidecar without stopping Ollama."
                            >
                              <button
                                type="button"
                                onClick={() => {
                                  setNotice("Restarting owned JARVIS backend...");
                                  void invoke("restart_backend")
                                    .then(() => {
                                      setNotice("Owned backend restarted cleanly.");
                                      void backendClient.retryConnection();
                                    })
                                    .catch((err) =>
                                      setError(err instanceof Error ? err.message : "Backend restart failed.")
                                    );
                                }}
                                className="inline-flex items-center gap-1.5 px-3 py-1.5 rounded-xl text-xs bg-white/10 hover:bg-white/16 border border-white/15 text-white cursor-pointer"
                              >
                                <RotateCcw size={12} />
                                Restart Backend
                              </button>
                            </SettingRow>
                          )}
                        </>
                      )}
                    </SettingCard>
                  </div>
                )}

                {section === "about" && (
                  <div className="space-y-5">
                    <div className="rounded-3xl bg-neutral-900/60 border border-white/10 p-6 flex flex-col items-center text-center space-y-3">
                      <BrandLogo size="xl" />
                      <div>
                        <h3 className="text-lg font-semibold text-white tracking-tight">
                          {settingsRuntime?.app_name || "J.A.R.V.I.S."}
                        </h3>
                        <p className="text-xs text-neutral-400">
                          Version {settingsRuntime?.app_version || "0.9.1"} ·{" "}
                          {settingsRuntime?.active_phase || "Phase 9.9"}
                        </p>
                      </div>
                      <p className="text-xs text-neutral-400 max-w-md leading-relaxed">
                        Local-first dual-personality desktop assistant featuring J.A.R.V.I.S. and FRIDAY, real-time voice &amp; computer vision, permanent memory, and GPU-accelerated fluid visuals.
                      </p>
                    </div>

                    <SettingCard>
                      <SettingRow label="Platform">
                        <span className="text-xs text-neutral-300">
                          {settingsRuntime
                            ? `${settingsRuntime.platform.system} (${settingsRuntime.platform.machine}) · Python ${settingsRuntime.platform.python}`
                            : "macOS Apple Silicon"}
                        </span>
                      </SettingRow>
                      <SettingRow label="Open-Source Acknowledgements">
                        <span className="text-xs text-neutral-400 flex items-center gap-1">
                          <Check size={12} className="text-emerald-400" />
                          Ollama · Qwen3 · Kokoro-82M · Sherpa-ONNX · Faster-Whisper · Tauri · React
                        </span>
                      </SettingRow>
                    </SettingCard>
                  </div>
                )}
              </>
            )}
          </div>
        </div>
      </div>
    </div>
  );
}
