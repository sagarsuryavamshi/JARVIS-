import {
  Activity,
  AppWindow,
  Brain,
  Eye,
  EyeOff,
  History,
  Lock,
  MessageSquarePlus,
  Mic,
  MicOff,
  Pin,
  Power,
  Settings,
  Sparkles,
  Unlock,
} from "lucide-react";
import { useAssistantStore } from "../stores/assistantStore";
import { isLightThemeId } from "../theme/themeEngine";
import type { OrbSizePreset } from "./floatingStore";

interface FloatingContextMenuProps {
  activePersonalityId: string;
  micMuted: boolean;
  voiceActive: boolean;
  orbSize: OrbSizePreset;
  positionLocked: boolean;
  alwaysOnTop: boolean;
  onOpenFullApp: () => void;
  onNewChat: () => void;
  onOpenHistory: () => void;
  onAskQuestion: () => void;
  onSwitchPersonality: (id: "jarvis" | "friday") => void;
  onToggleMute: () => void;
  onChangeSize: (size: OrbSizePreset) => void;
  onToggleLock: () => void;
  onToggleAlwaysOnTop: () => void;
  onHideFloating: () => void;
  onOpenDashboard: (tab: "memory" | "vision" | "tasks") => void;
  onOpenSettings: () => void;
  onQuit: () => void;
  onClose: () => void;
}

const SIZE_OPTIONS: Array<[OrbSizePreset, string]> = [
  ["small", "64"],
  ["medium", "96"],
  ["large", "128"],
  ["xlarge", "160"],
];

export function FloatingContextMenu({
  activePersonalityId,
  micMuted,
  voiceActive,
  orbSize,
  positionLocked,
  alwaysOnTop,
  onOpenFullApp,
  onNewChat,
  onOpenHistory,
  onAskQuestion,
  onSwitchPersonality,
  onToggleMute,
  onChangeSize,
  onToggleLock,
  onToggleAlwaysOnTop,
  onHideFloating,
  onOpenDashboard,
  onOpenSettings,
  onQuit,
  onClose,
}: FloatingContextMenuProps) {
  const isJarvis = activePersonalityId.toLowerCase() !== "friday";
  const resolvedTheme = useAssistantStore((s) => s.resolvedTheme);
  const isLightTheme = isLightThemeId(resolvedTheme);

  const itemCls = isLightTheme
    ? "w-full flex items-center justify-between gap-2.5 px-2.5 py-1.5 rounded-lg text-[12px] text-[var(--j-text)] hover:bg-black/6 transition-colors cursor-pointer text-left"
    : "w-full flex items-center justify-between gap-2.5 px-2.5 py-1.5 rounded-lg text-[12px] text-neutral-200 hover:bg-white/10 hover:text-white transition-colors cursor-pointer text-left";

  const dividerCls = isLightTheme ? "my-1 h-px bg-[var(--j-border)]" : "my-1 h-px bg-white/10";

  return (
    <div
      onClick={(e) => e.stopPropagation()}
      onContextMenu={(e) => e.preventDefault()}
      className={`pointer-events-auto w-[238px] rounded-2xl backdrop-blur-2xl border p-1.5 select-none ${
        isLightTheme
          ? "bg-[var(--j-surface)]/96 border-[var(--j-border)] shadow-[0_18px_46px_rgba(36,35,31,0.18)] text-[var(--j-text)]"
          : "bg-neutral-950/94 border-white/12 shadow-[0_22px_54px_rgba(0,0,0,0.72)] text-neutral-200"
      }`}
    >
      <button
        type="button"
        onClick={() => {
          onClose();
          onOpenFullApp();
        }}
        className={itemCls}
      >
        <span className="flex items-center gap-2">
          <AppWindow size={13} className="text-neutral-400" />
          Open Full Application
        </span>
        <span className="text-[10px] text-neutral-500">⌥⇧J</span>
      </button>

      <button
        type="button"
        onClick={() => {
          onClose();
          onAskQuestion();
        }}
        className={itemCls}
      >
        <span className="flex items-center gap-2">
          <Sparkles size={13} className="text-neutral-400" />
          Ask a Question
        </span>
      </button>

      <button
        type="button"
        onClick={() => {
          onClose();
          onNewChat();
        }}
        className={itemCls}
      >
        <span className="flex items-center gap-2">
          <MessageSquarePlus size={13} className="text-neutral-400" />
          New Chat
        </span>
      </button>

      <button
        type="button"
        onClick={() => {
          onClose();
          onOpenHistory();
        }}
        className={itemCls}
      >
        <span className="flex items-center gap-2">
          <History size={13} className="text-neutral-400" />
          Chat History
        </span>
      </button>

      <div className={dividerCls} />

      <button
        type="button"
        onClick={() => {
          onClose();
          onSwitchPersonality("jarvis");
        }}
        className={`${itemCls} ${
          isJarvis
            ? isLightTheme
              ? "!text-sky-700 bg-sky-500/12 font-medium"
              : "text-sky-300 bg-sky-500/10"
            : ""
        }`}
      >
        <span className="flex items-center gap-2">
          <span className="h-2 w-2 rounded-full bg-sky-400" />
          Switch to J.A.R.V.I.S.
        </span>
        {isJarvis && (
          <span className={`text-[10px] ${isLightTheme ? "text-sky-700" : "text-sky-400"}`}>
            Active
          </span>
        )}
      </button>

      <button
        type="button"
        onClick={() => {
          onClose();
          onSwitchPersonality("friday");
        }}
        className={`${itemCls} ${
          !isJarvis
            ? isLightTheme
              ? "!text-pink-700 bg-pink-500/12 font-medium"
              : "text-pink-300 bg-pink-500/10"
            : ""
        }`}
      >
        <span className="flex items-center gap-2">
          <span className="h-2 w-2 rounded-full bg-pink-400" />
          Switch to FRIDAY
        </span>
        {!isJarvis && (
          <span className={`text-[10px] ${isLightTheme ? "text-pink-700" : "text-pink-400"}`}>
            Active
          </span>
        )}
      </button>

      <button
        type="button"
        onClick={() => {
          onClose();
          onToggleMute();
        }}
        className={itemCls}
      >
        <span className="flex items-center gap-2">
          {micMuted || !voiceActive ? (
            <MicOff size={13} className="text-amber-300" />
          ) : (
            <Mic size={13} className="text-emerald-300" />
          )}
          {voiceActive ? (micMuted ? "Unmute Microphone" : "Mute Microphone") : "Enable Voice Mic"}
        </span>
        <span className="text-[10px] text-neutral-500">⌥M</span>
      </button>

      <div className={dividerCls} />

      <div className="px-2.5 py-1.5 flex items-center justify-between gap-2">
        <span className={`text-[11px] ${isLightTheme ? "text-[var(--j-text-muted)]" : "text-neutral-400"}`}>
          Orb Size
        </span>
        <div
          className={`flex items-center gap-1 rounded-lg p-0.5 ${
            isLightTheme ? "bg-[var(--j-bg-secondary)] border border-[var(--j-border)]" : "bg-neutral-900/90"
          }`}
        >
          {SIZE_OPTIONS.map(([preset, px]) => (
            <button
              key={preset}
              type="button"
              onClick={() => onChangeSize(preset)}
              className={`px-1.5 py-0.5 rounded text-[10px] transition-colors cursor-pointer ${
                orbSize === preset
                  ? isLightTheme
                    ? "bg-[var(--j-surface)] text-[var(--j-text)] font-semibold shadow-xs"
                    : "bg-white/15 text-white font-medium"
                  : isLightTheme
                  ? "text-[var(--j-text-muted)] hover:text-[var(--j-text)]"
                  : "text-neutral-400 hover:text-white"
              }`}
              title={`${preset} (${px}px)`}
            >
              {px}
            </button>
          ))}
        </div>
      </div>

      <button
        type="button"
        onClick={() => {
          onToggleLock();
          onClose();
        }}
        className={itemCls}
      >
        <span className="flex items-center gap-2">
          {positionLocked ? <Unlock size={13} className="text-neutral-400" /> : <Lock size={13} className="text-neutral-400" />}
          {positionLocked ? "Unlock Position" : "Lock Position"}
        </span>
      </button>

      <button
        type="button"
        onClick={() => {
          onToggleAlwaysOnTop();
          onClose();
        }}
        className={itemCls}
      >
        <span className="flex items-center gap-2">
          <Pin size={13} className={alwaysOnTop ? "text-sky-300" : "text-neutral-400"} />
          Always on Top
        </span>
        <span className="text-[10px] text-neutral-400">{alwaysOnTop ? "On" : "Off"}</span>
      </button>

      <button
        type="button"
        onClick={() => {
          onClose();
          onHideFloating();
        }}
        className={itemCls}
      >
        <span className="flex items-center gap-2">
          <EyeOff size={13} className="text-neutral-400" />
          Hide Floating Assistant
        </span>
        <span className="text-[10px] text-neutral-500">⌥J</span>
      </button>

      <button
        type="button"
        onClick={() => {
          onClose();
          onOpenDashboard("memory");
        }}
        className={itemCls}
      >
        <span className="flex items-center gap-2">
          <Brain size={13} className="text-neutral-400" />
          Manage Memories
        </span>
      </button>

      <button
        type="button"
        onClick={() => {
          onClose();
          onOpenDashboard("vision");
        }}
        className={itemCls}
      >
        <span className="flex items-center gap-2">
          <Eye size={13} className="text-neutral-400" />
          Open Computer Vision
        </span>
      </button>

      <button
        type="button"
        onClick={() => {
          onClose();
          onOpenDashboard("tasks");
        }}
        className={itemCls}
      >
        <span className="flex items-center gap-2">
          <Activity size={13} className="text-neutral-400" />
          View Active Tasks
        </span>
      </button>

      <div className={dividerCls} />

      <button
        type="button"
        onClick={() => {
          onClose();
          onOpenSettings();
        }}
        className={itemCls}
      >
        <span className="flex items-center gap-2">
          <Settings size={13} className="text-neutral-400" />
          Open Settings
        </span>
      </button>

      <div className={dividerCls} />

      <button
        type="button"
        onClick={() => {
          onClose();
          onQuit();
        }}
        className={`w-full flex items-center gap-2 px-2.5 py-1.5 rounded-lg text-[12px] transition-colors cursor-pointer text-left ${
          isLightTheme
            ? "text-rose-600 hover:bg-rose-500/12 hover:text-rose-700"
            : "text-rose-300 hover:bg-rose-500/15 hover:text-rose-200"
        }`}
      >
        <Power size={13} />
        Quit Application
      </button>
    </div>
  );
}
