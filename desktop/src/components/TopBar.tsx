import { getCurrentWindow } from "@tauri-apps/api/window";
import {
  Activity,
  Brain,
  Eye,
  MessageSquare,
  Minus,
  Orbit,
  PanelLeft,
  PanelLeftClose,
  PictureInPicture2,
  Settings,
  Square,
  X,
} from "lucide-react";
import { isTauriEnv, switchAppMode } from "../floating/floatingStore";
import {
  useAssistant,
  useBackend,
  useConversation,
  usePersonality,
} from "../hooks/useAssistant";
import { useAssistantStore } from "../stores/assistantStore";
import { isMacOSClient } from "../utils/platform";

export function TopBar() {
  const { personality, personalities, switchPersonality } = usePersonality();
  const { connected } = useBackend();
  const { messages } = useConversation();
  const {
    interfaceMode,
    setInterfaceMode,
    sidebarOpen,
    setSidebarOpen,
    settingsOpen,
    setSettingsOpen,
  } = useAssistant();
  const activeDashboard = useAssistantStore((s) => s.activeDashboard);
  const setActiveDashboard = useAssistantStore((s) => s.setActiveDashboard);
  const pendingApproval = useAssistantStore((s) => s.pendingApproval);
  const taskRunning = useAssistantStore((s) => s.taskRunning);
  const floatingEnabled = useAssistantStore((s) => s.appSettings?.floating.enabled ?? true);

  const isFriday = personality.id.toLowerCase() === "friday";
  const isMac = isMacOSClient();
  const modLabel = isMac ? "⌘" : "Ctrl+";
  const altLabel = isMac ? "⌥" : "Alt+";

  const handleCyclePersonality = () => {
    if (!connected || personalities.length < 2) return;
    const idx = personalities.findIndex((p) => p.id === personality.id);
    const next = personalities[(idx + 1) % personalities.length];
    if (next && next.id !== personality.id) {
      switchPersonality(next.id);
    }
  };

  return (
    <header
      data-tauri-drag-region
      onMouseDown={(e) => {
        if (e.button !== 0 || !isTauriEnv()) return;
        const target = e.target as HTMLElement | null;
        if (target?.closest('button, input, select, textarea, a, [data-no-drag="true"]')) {
          return;
        }
        void getCurrentWindow().startDragging().catch(() => {});
      }}
      onDoubleClick={(e) => {
        if (!isTauriEnv()) return;
        const target = e.target as HTMLElement | null;
        if (target?.closest('button, input, select, textarea, a, [data-no-drag="true"]')) {
          return;
        }
        void getCurrentWindow().toggleMaximize().catch(() => {});
      }}
      className="relative z-20 flex items-center justify-between px-6 pt-7 pb-3 select-none"
    >
      {/* Left: Conversation History Sidebar Trigger + Quick Mode Toggle */}
      <div className="flex items-center gap-2">
        <button
          type="button"
          aria-label={sidebarOpen ? "Close sidebar" : "Open sidebar"}
          title={sidebarOpen ? `Hide sidebar (${modLabel}K)` : `Open sidebar (${modLabel}K)`}
          onClick={() => {
            setSidebarOpen(!sidebarOpen);
            setSettingsOpen(false);
          }}
          className={`p-2 rounded-xl transition-colors cursor-pointer ${
            sidebarOpen
              ? "bg-white/10 text-white"
              : "text-neutral-400 hover:text-white hover:bg-neutral-900"
          }`}
        >
          {sidebarOpen ? <PanelLeftClose size={17} /> : <PanelLeft size={17} />}
        </button>

        {(interfaceMode === "chat" || messages.length > 0) && (
          <button
            type="button"
            title={interfaceMode === "chat" ? "Return to immersive orb mode" : "Open chat mode"}
            onClick={() =>
              setInterfaceMode(interfaceMode === "chat" ? "immersive" : "chat")
            }
            className="inline-flex items-center gap-1.5 px-2.5 py-1 rounded-full bg-neutral-900/75 border border-neutral-800/80 text-[11px] text-neutral-400 hover:text-white transition-colors cursor-pointer"
          >
            {interfaceMode === "chat" ? (
              <>
                <Orbit size={12} />
                <span>Orb</span>
              </>
            ) : (
              <>
                <MessageSquare size={12} />
                <span>Chat ({messages.length})</span>
              </>
            )}
          </button>
        )}
      </div>

      {/* Center: Clickable Active Personality Switcher */}
      <button
        type="button"
        onClick={handleCyclePersonality}
        disabled={!connected || personalities.length < 2}
        title="Click to switch personality (J.A.R.V.I.S. / FRIDAY)"
        aria-label={`Active personality ${personality.assistant_name}. Click to switch`}
        className={`text-sm tracking-[0.22em] uppercase font-medium px-3 py-1 rounded-full transition-colors duration-700 cursor-pointer disabled:cursor-default ${
          isFriday
            ? "text-pink-100 hover:text-white hover:bg-pink-500/10"
            : "text-sky-100 hover:text-white hover:bg-sky-500/10"
        }`}
      >
        {personality.assistant_name}
      </button>

      {/* Right: Dashboards, Floating Mode Trigger + Settings */}
      <div className="relative flex items-center gap-1">
        {(
          [
            { id: "memory", title: "Memory Management", icon: Brain },
            { id: "vision", title: "Computer Vision", icon: Eye },
            { id: "tasks", title: "Live Agent Activity", icon: Activity },
          ] as const
        ).map(({ id, title, icon: Icon }) => {
          const isOpen = activeDashboard === id;
          const alertDot = id === "tasks" && (Boolean(pendingApproval) || taskRunning);
          return (
            <button
              key={id}
              type="button"
              title={title}
              aria-label={title}
              onClick={() => {
                setSettingsOpen(false);
                setSidebarOpen(false);
                setActiveDashboard(isOpen ? null : id);
              }}
              className={`relative p-2 rounded-full transition-colors cursor-pointer ${
                isOpen
                  ? "bg-white/10 text-white"
                  : "text-neutral-400 hover:text-white hover:bg-neutral-900"
              }`}
            >
              <Icon size={15} />
              {alertDot && (
                <span
                  className={`absolute top-1.5 right-1.5 h-1.5 w-1.5 rounded-full ${
                    pendingApproval ? "bg-amber-400" : isFriday ? "bg-pink-400" : "bg-sky-400"
                  }`}
                />
              )}
            </button>
          );
        })}

        <button
          type="button"
          disabled={!floatingEnabled}
          title={
            floatingEnabled
              ? `Switch to Floating Assistant (${altLabel}J)`
              : "Floating Assistant is disabled in Settings"
          }
          aria-label="Switch to floating assistant"
          onClick={() => {
            if (!floatingEnabled) return;
            setSettingsOpen(false);
            setSidebarOpen(false);
            void switchAppMode("floating");
          }}
          className="inline-flex items-center gap-1.5 px-2.5 py-1.5 rounded-full text-[11px] text-neutral-400 hover:text-white hover:bg-neutral-900 border border-transparent hover:border-neutral-800 transition-colors cursor-pointer disabled:opacity-40 disabled:cursor-not-allowed"
        >
          <PictureInPicture2 size={14} />
          <span className="hidden sm:inline">Float</span>
        </button>

        <button
          type="button"
          aria-label="Settings"
          title={`Settings (${modLabel},)`}
          onClick={() => {
            setSettingsOpen(!settingsOpen);
            setSidebarOpen(false);
          }}
          className="p-2.5 rounded-full text-neutral-400 hover:text-white hover:bg-neutral-900 transition-colors cursor-pointer"
        >
          {settingsOpen ? <X size={18} /> : <Settings size={18} />}
        </button>

        {!isMac && (
          <div
            data-no-drag="true"
            className="ml-1.5 pl-1.5 border-l border-white/10 flex items-center gap-0.5"
          >
            <button
              type="button"
              aria-label="Minimize window"
              title="Minimize"
              onClick={() => {
                if (isTauriEnv()) void getCurrentWindow().minimize().catch(() => {});
              }}
              className="p-2 rounded-lg text-neutral-400 hover:text-white hover:bg-white/10 transition-colors cursor-pointer"
            >
              <Minus size={14} />
            </button>
            <button
              type="button"
              aria-label="Maximize or restore window"
              title="Maximize / Restore"
              onClick={() => {
                if (isTauriEnv()) void getCurrentWindow().toggleMaximize().catch(() => {});
              }}
              className="p-2 rounded-lg text-neutral-400 hover:text-white hover:bg-white/10 transition-colors cursor-pointer"
            >
              <Square size={12} />
            </button>
            <button
              type="button"
              aria-label="Close window"
              title="Close"
              onClick={() => {
                if (isTauriEnv()) void getCurrentWindow().close().catch(() => {});
              }}
              className="p-2 rounded-lg text-neutral-400 hover:text-white hover:bg-rose-500/80 transition-colors cursor-pointer"
            >
              <X size={14} />
            </button>
          </div>
        )}
      </div>
    </header>
  );
}
