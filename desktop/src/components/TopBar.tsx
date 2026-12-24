import { Menu, MessageSquare, Orbit, Settings, X } from "lucide-react";
import {
  useAssistant,
  useBackend,
  useConversation,
  usePersonality,
} from "../hooks/useAssistant";
import type { ReducedMotionPreference } from "../types/assistant";

export function TopBar() {
  const { personality, personalities, switchPersonality } = usePersonality();
  const { connected, info, ollama, retryConnection } = useBackend();
  const { messages } = useConversation();
  const {
    interfaceMode,
    setInterfaceMode,
    sidebarOpen,
    setSidebarOpen,
    settingsOpen,
    setSettingsOpen,
    starsEnabled,
    setStarsEnabled,
    reducedMotionPref,
    setReducedMotionPref,
    preferences,
    updatePreferences,
  } = useAssistant();

  const isFriday = personality.id.toLowerCase() === "friday";

  const handleCyclePersonality = () => {
    if (!connected || personalities.length < 2) return;
    const idx = personalities.findIndex((p) => p.id === personality.id);
    const next = personalities[(idx + 1) % personalities.length];
    if (next && next.id !== personality.id) {
      switchPersonality(next.id);
    }
  };

  return (
    <header className="relative z-20 flex items-center justify-between px-6 pt-7 pb-3 select-none">
      {/* Left: Conversation History Sidebar Trigger + Quick Mode Toggle */}
      <div className="flex items-center gap-2">
        <button
          type="button"
          aria-label="Toggle conversations sidebar"
          title="Conversations (Cmd+K)"
          onClick={() => {
            setSidebarOpen(!sidebarOpen);
            setSettingsOpen(false);
          }}
          className="p-2.5 rounded-full text-neutral-400 hover:text-white hover:bg-neutral-900 transition-colors cursor-pointer"
        >
          <Menu size={18} />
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

      {/* Right: Settings */}
      <div className="relative">
        <button
          type="button"
          aria-label="Settings"
          onClick={() => {
            setSettingsOpen(!settingsOpen);
            setSidebarOpen(false);
          }}
          className="p-2.5 rounded-full text-neutral-400 hover:text-white hover:bg-neutral-900 transition-colors cursor-pointer"
        >
          {settingsOpen ? <X size={18} /> : <Settings size={18} />}
        </button>

        {settingsOpen && (
          <div className="absolute right-0 mt-2 w-80 rounded-2xl bg-neutral-950/95 backdrop-blur-xl border border-neutral-800/80 p-4 shadow-2xl text-xs space-y-3">
            <div className="text-[11px] uppercase tracking-widest text-neutral-500">
              Runtime Status
            </div>

            <div className="flex items-center justify-between text-neutral-300">
              <span>Python Backend</span>
              <span className={connected ? "text-emerald-400" : "text-rose-400"}>
                {connected ? "Connected" : "Disconnected"}
              </span>
            </div>

            <div className="flex items-center justify-between text-neutral-300">
              <span>Ollama ({ollama.model})</span>
              <span className={ollama.reachable ? "text-emerald-400" : "text-amber-400"}>
                {ollama.reachable ? "Online" : "Offline"}
              </span>
            </div>

            {info?.pid && (
              <div className="flex items-center justify-between text-neutral-500">
                <span>Backend PID / Port</span>
                <span>
                  {info.pid} / {info.port}
                </span>
              </div>
            )}

            <div className="h-px bg-neutral-800/80" />

            <div className="text-[11px] uppercase tracking-widest text-neutral-500">
              Chat & Interface
            </div>

            <div className="flex items-center justify-between text-neutral-300">
              <span>Restore Last Chat</span>
              <input
                type="checkbox"
                checked={preferences.restore_last_conversation}
                onChange={(e) =>
                  void updatePreferences({ restore_last_conversation: e.target.checked })
                }
                className="accent-sky-400 cursor-pointer"
              />
            </div>

            <div className="flex items-center justify-between text-neutral-300">
              <span>Auto-read Typed Replies</span>
              <input
                type="checkbox"
                checked={preferences.auto_speak_replies}
                onChange={(e) =>
                  void updatePreferences({ auto_speak_replies: e.target.checked })
                }
                className="accent-sky-400 cursor-pointer"
              />
            </div>

            <div className="flex items-center justify-between text-neutral-300">
              <span>Show Timestamps</span>
              <input
                type="checkbox"
                checked={preferences.show_timestamps}
                onChange={(e) =>
                  void updatePreferences({ show_timestamps: e.target.checked })
                }
                className="accent-sky-400 cursor-pointer"
              />
            </div>

            <div className="flex items-center justify-between text-neutral-300">
              <span>Starfield Background</span>
              <button
                type="button"
                role="switch"
                aria-checked={starsEnabled}
                aria-label="Toggle starfield background"
                onClick={() => setStarsEnabled(!starsEnabled)}
                className={`relative inline-flex h-5 w-9 items-center rounded-full transition-colors duration-500 cursor-pointer ${
                  starsEnabled ? (isFriday ? "bg-pink-500" : "bg-sky-600") : "bg-neutral-800"
                }`}
              >
                <span
                  className={`inline-block h-3.5 w-3.5 transform rounded-full bg-white transition-transform ${
                    starsEnabled ? "translate-x-4.5" : "translate-x-1"
                  }`}
                />
              </button>
            </div>

            <div className="flex items-center justify-between text-neutral-300 gap-2">
              <span>Motion</span>
              <div className="flex items-center rounded-lg bg-neutral-900 p-0.5 text-[11px]">
                {(
                  [
                    ["auto", "Auto"],
                    ["reduced", "Reduced"],
                    ["full", "Full"],
                  ] as Array<[ReducedMotionPreference, string]>
                ).map(([value, label]) => (
                  <button
                    key={value}
                    type="button"
                    onClick={() => setReducedMotionPref(value)}
                    className={`px-2 py-1 rounded-md transition-colors cursor-pointer ${
                      reducedMotionPref === value
                        ? "bg-neutral-700 text-white"
                        : "text-neutral-400 hover:text-white"
                    }`}
                  >
                    {label}
                  </button>
                ))}
              </div>
            </div>

            <button
              type="button"
              onClick={() => {
                retryConnection();
                setSettingsOpen(false);
              }}
              className="w-full py-2 rounded-xl bg-neutral-900 hover:bg-neutral-800 text-neutral-200 transition-colors cursor-pointer"
            >
              Reconnect / Restart Backend
            </button>
          </div>
        )}
      </div>
    </header>
  );
}
